#!/usr/bin/env python3
"""Quick diagnostic for DF-TIMIT setup.

Usage:
    python scripts/verify_dftimit_setup.py

Checks:
    - Directory structure exists
    - Videos can be discovered
    - Labels can be derived
    - Sample counts by label
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from avt2_dwf.data.preprocessing.pipeline import (
    _DEFAULT_FAKE_MARKERS,
    _DEFAULT_REAL_MARKERS,
    derive_clip_id,
    derive_label,
    discover_videos,
)


def main() -> None:
    """Run diagnostics."""
    script_root = Path(__file__).parent.parent
    raw_root = script_root / "data" / "raw" / "dftimit"

    print("=" * 70)
    print("DF-TIMIT SETUP VERIFICATION")
    print("=" * 70)
    print()

    # Check structure
    print("1. Checking directory structure...")
    print(f"   Raw root: {raw_root}")

    if not raw_root.exists():
        print("   ❌ Raw root does not exist!")
        print("   → Run: bash scripts/setup_dftimit.sh")
        return

    print("   ✓ Raw root exists")

    dirs_to_check = {
        "real": raw_root / "real",
        "fake/hq": raw_root / "fake" / "hq",
        "fake/lq": raw_root / "fake" / "lq",
    }

    for label, path in dirs_to_check.items():
        if path.exists():
            print(f"   ✓ {label}: {path}")
        else:
            print(f"   ❌ {label}: {path} (missing)")

    print()

    # Discover videos
    print("2. Discovering videos...")
    videos = discover_videos(raw_root)
    print(f"   Found: {len(videos)} video(s)")

    if not videos:
        print("   ❌ No videos found!")
        print("   → Check if symlinks or copies are in place")
        return

    print()

    # Derive labels
    print("3. Deriving labels (sampling first 20 videos)...")
    print()

    label_counts = defaultdict(int)
    sample_videos = videos[:20]

    for video in sample_videos:
        clip_id = derive_clip_id(video, raw_root)
        label = derive_label(video, raw_root,
                           fake_markers=_DEFAULT_FAKE_MARKERS,
                           real_markers=_DEFAULT_REAL_MARKERS)
        label_counts[label if label else "UNKNOWN"] += 1
        status = "✓" if label else "❌"
        print(f"   {status} {clip_id}: {label}")

    print()

    # Count all
    print("4. Counting all videos by label...")
    all_counts = defaultdict(int)

    for video in videos:
        label = derive_label(video, raw_root,
                           fake_markers=_DEFAULT_FAKE_MARKERS,
                           real_markers=_DEFAULT_REAL_MARKERS)
        all_counts[label if label else "UNKNOWN"] += 1

    total = sum(all_counts.values())
    for label, count in sorted(all_counts.items()):
        pct = 100 * count / total if total > 0 else 0
        print(f"   {label:10s}: {count:4d} ({pct:5.1f}%)")

    print()
    print(f"   Total: {total} videos")

    # Final check
    print()
    print("=" * 70)
    if all_counts.get("UNKNOWN", 0) == 0 and total >= 100:
        print("✓ SETUP LOOKS GOOD!")
        print()
        print("Next: run preprocessing")
        print()
        print("  python scripts/preprocess.py")
        print()
    else:
        print("⚠️  ISSUES DETECTED")
        if all_counts.get("UNKNOWN", 0) > 0:
            print(f"  - {all_counts['UNKNOWN']} videos with unknown label")
            print("  - Check fake_markers and real_markers in configs/data/dftimit.yaml")
        if total < 100:
            print(f"  - Only {total} videos found (expected > 100)")
            print("  - Check: bash scripts/setup_dftimit.sh")
        print()
    print("=" * 70)


if __name__ == "__main__":
    main()
