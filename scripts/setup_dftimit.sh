#!/usr/bin/env bash
# Setup helper script: organize DF-TIMIT raw data with symlinks.
# Usage: bash scripts/setup_dftimit.sh [--copy]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_RAW="${SCRIPT_DIR}/data/raw/dftimit"

echo "========================================================================"
echo "DF-TIMIT DATA SETUP"
echo "========================================================================"
echo ""
echo "This script will organize VidTimit and DeepfakeTIMIT datasets."
echo "Default: create symlinks (saves disk space)"
echo "Option:  --copy   to copy files instead"
echo ""

# Check if datasets exist
if [ ! -d "${SCRIPT_DIR}/VidTimit" ]; then
    echo "❌ ERROR: VidTimit not found at ${SCRIPT_DIR}/VidTimit"
    exit 1
fi

if [ ! -d "${SCRIPT_DIR}/DeepfakeTIMIT" ]; then
    echo "❌ ERROR: DeepfakeTIMIT not found at ${SCRIPT_DIR}/DeepfakeTIMIT"
    exit 1
fi

echo "✓ Found VidTimit at ${SCRIPT_DIR}/VidTimit"
echo "✓ Found DeepfakeTIMIT at ${SCRIPT_DIR}/DeepfakeTIMIT"
echo ""

# Create structure
echo "Creating directory structure..."
mkdir -p "${DATA_RAW}/real"
mkdir -p "${DATA_RAW}/fake/hq"
mkdir -p "${DATA_RAW}/fake/lq"

if [ "$1" == "--copy" ]; then
    # Copy mode
    echo ""
    echo "Copying files (this may take a while)..."
    echo ""
    
    if [ -d "${DATA_RAW}/real/vidtimit" ]; then
        echo "  ⚠️  ${DATA_RAW}/real/vidtimit already exists, skipping..."
    else
        echo "  → Copying VidTimit to real/vidtimit..."
        cp -r "${SCRIPT_DIR}/VidTimit" "${DATA_RAW}/real/vidtimit"
        echo "    ✓ Done"
    fi
    
    if [ -d "${DATA_RAW}/fake/hq/deepfaketimit" ]; then
        echo "  ⚠️  ${DATA_RAW}/fake/hq/deepfaketimit already exists, skipping..."
    else
        echo "  → Copying DeepfakeTIMIT/higher_quality to fake/hq/..."
        cp -r "${SCRIPT_DIR}/DeepfakeTIMIT/higher_quality" "${DATA_RAW}/fake/hq/deepfaketimit"
        echo "    ✓ Done"
    fi
    
    if [ -d "${DATA_RAW}/fake/lq/deepfaketimit" ]; then
        echo "  ⚠️  ${DATA_RAW}/fake/lq/deepfaketimit already exists, skipping..."
    else
        echo "  → Copying DeepfakeTIMIT/lower_quality to fake/lq/..."
        cp -r "${SCRIPT_DIR}/DeepfakeTIMIT/lower_quality" "${DATA_RAW}/fake/lq/deepfaketimit"
        echo "    ✓ Done"
    fi
else
    # Symlink mode (default)
    echo ""
    echo "Creating symlinks (fast, saves disk space)..."
    echo ""
    
    # Absolute symlink targets (robust regardless of nesting depth).
    if [ -L "${DATA_RAW}/real/vidtimit" ] || [ -d "${DATA_RAW}/real/vidtimit" ]; then
        echo "  ⚠️  ${DATA_RAW}/real/vidtimit already exists, skipping..."
    else
        echo "  → Linking VidTimit → real/vidtimit"
        ln -s "${SCRIPT_DIR}/VidTimit" "${DATA_RAW}/real/vidtimit"
        echo "    ✓ Done"
    fi

    if [ -L "${DATA_RAW}/fake/hq/deepfaketimit" ] || [ -d "${DATA_RAW}/fake/hq/deepfaketimit" ]; then
        echo "  ⚠️  ${DATA_RAW}/fake/hq/deepfaketimit already exists, skipping..."
    else
        echo "  → Linking DeepfakeTIMIT/higher_quality → fake/hq/deepfaketimit"
        ln -s "${SCRIPT_DIR}/DeepfakeTIMIT/higher_quality" "${DATA_RAW}/fake/hq/deepfaketimit"
        echo "    ✓ Done"
    fi

    if [ -L "${DATA_RAW}/fake/lq/deepfaketimit" ] || [ -d "${DATA_RAW}/fake/lq/deepfaketimit" ]; then
        echo "  ⚠️  ${DATA_RAW}/fake/lq/deepfaketimit already exists, skipping..."
    else
        echo "  → Linking DeepfakeTIMIT/lower_quality → fake/lq/deepfaketimit"
        ln -s "${SCRIPT_DIR}/DeepfakeTIMIT/lower_quality" "${DATA_RAW}/fake/lq/deepfaketimit"
        echo "    ✓ Done"
    fi
fi

echo ""
echo "========================================================================"
echo "SETUP COMPLETE"
echo "========================================================================"
echo ""
echo "Raw data structure:"
echo ""
tree -L 2 "${DATA_RAW}" 2>/dev/null || find "${DATA_RAW}" -type d -o -type l | head -20
echo ""
echo "Next: run preprocessing with enhanced logging:"
echo ""
echo "  python scripts/preprocess.py                # default config"
echo "  python scripts/preprocess.py data=dftimit   # explicit dataset"
echo ""
echo "To see all options:"
echo ""
echo "  python scripts/preprocess.py --help"
echo "  python scripts/preprocess.py --cfg job | head -50"
echo ""
echo "========================================================================"
