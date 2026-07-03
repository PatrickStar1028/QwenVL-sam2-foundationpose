# SAM2 Checkpoint

Place the SAM2 checkpoint used by the realtime mask service here, for example:

```text
sam2/checkpoints/sam2.1_hiera_b+.pt
```

The checkpoint is intentionally not committed to Git because it is a large model
artifact. Start `src/WebAPI/sam2_api.py` with `--checkpoint_path` if you keep it
in another location.
