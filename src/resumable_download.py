import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request


def md5_file(path, chunk_size=1024 * 1024 * 8):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_size(url, timeout):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
        return int(length) if length else None


def download(url, output, expected_md5=None, expected_size=None, retries=20, timeout=60):
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    partial = output + ".part"

    if os.path.exists(output):
        if expected_size and os.path.getsize(output) != expected_size:
            print(f"Existing file size mismatch, resuming via {partial}", flush=True)
            os.replace(output, partial)
        elif expected_md5:
            actual = md5_file(output)
            if actual.lower() == expected_md5.lower():
                print(f"Already complete and verified: {output}", flush=True)
                return
            print(f"Existing file MD5 mismatch: {actual}; resuming via {partial}", flush=True)
            os.replace(output, partial)
        else:
            print(f"Already exists: {output}", flush=True)
            return

    start = os.path.getsize(partial) if os.path.exists(partial) else 0
    total = expected_size
    if total is None:
        try:
            total = remote_size(url, timeout)
        except Exception:
            total = None

    for attempt in range(1, retries + 1):
        headers = {}
        mode = "ab"
        if os.path.exists(partial):
            start = os.path.getsize(partial)
        else:
            start = 0
        if start:
            headers["Range"] = f"bytes={start}-"

        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                if start and status == 200:
                    print("Server ignored Range request; restarting download.", flush=True)
                    mode = "wb"
                    start = 0

                downloaded = start
                last_report = time.time()
                with open(partial, mode) as handle:
                    while True:
                        chunk = response.read(1024 * 1024 * 4)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_report >= 10:
                            if total:
                                pct = downloaded * 100 / total
                                print(f"Downloaded {downloaded}/{total} bytes ({pct:.2f}%)", flush=True)
                            else:
                                print(f"Downloaded {downloaded} bytes", flush=True)
                            last_report = now

            final_size = os.path.getsize(partial)
            if total and final_size < total:
                raise RuntimeError(f"incomplete download: {final_size}/{total} bytes")
            os.replace(partial, output)

            if expected_size and os.path.getsize(output) != expected_size:
                raise RuntimeError(
                    f"size check failed: {os.path.getsize(output)} != {expected_size}"
                )
            if expected_md5:
                actual = md5_file(output)
                if actual.lower() != expected_md5.lower():
                    raise RuntimeError(f"MD5 check failed: {actual} != {expected_md5}")
            print(f"Download complete: {output}", flush=True)
            return
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            print(f"Attempt {attempt}/{retries} failed: {exc}", flush=True)
            if attempt == retries:
                raise
            time.sleep(min(60, 2 * attempt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md5")
    parser.add_argument("--size", type=int)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    download(args.url, args.out, args.md5, args.size, args.retries, args.timeout)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; partial file kept for resume.", file=sys.stderr)
        raise
