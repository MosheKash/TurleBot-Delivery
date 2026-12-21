"""Drop the model files from the page cache (no sudo needed), so every run starts the same:
the Jetson's GPU allocator cannot reclaim file cache, and a full cache caused CUDA OOM before."""
import glob
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
PATTERNS = [ROOT + '/llm/models/*.gguf', ROOT + '/whisper_cpp/models/*.bin',
            ROOT + '/bench/*.onnx', ROOT + '/bench/*.engine',
            '~/.cache/huggingface/hub/models--CIDAS--clipseg-rd64-refined/blobs/*']
n = 0
for pat in PATTERNS:
    for p in glob.glob(os.path.expanduser(pat)):
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        n += 1
print(f'evicted {n} files from the page cache')
