#!/usr/bin/env bash
#
# Rebuild the entire FSE 560 deliverable end-to-end.
#
# Usage:
#   # default — re-ingest the Gmail folder, retrain, rebuild paper + zip:
#   bash rebuild_with_real_data.sh
#
#   # alternative — point at a custom Gmail folder and/or labeled CSV:
#   bash rebuild_with_real_data.sh --gmail "/path/to/Gmail"
#   bash rebuild_with_real_data.sh --csv   "/path/to/labeled.csv"
#   bash rebuild_with_real_data.sh --gmail "/path/Gmail" --csv "/path/x.csv"
#
# What it does:
#   1) Re-ingests email .txt threads from the Gmail folder into a labeled CSV
#      (skipped if you supplied --csv directly, or if the Gmail folder is missing)
#   2) Re-ingests the PULSE Work Instructions .docx files into the KB JSON
#      (only if the Work Instructions folder is present at its expected path)
#   3) Trains the MLP on the resulting (blended) labeled corpus
#   4) Runs the head-to-head MLP-vs-aggregator evaluation
#   5) Regenerates the report .docx and exports a fresh PDF
#   6) Repackages the submission zip with the ASUID-bearing filename
#
set -euo pipefail

# ---- arg parsing -----------------------------------------------------
GMAIL=""
CSV=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gmail) GMAIL="$2"; shift 2 ;;
    --csv)   CSV="$2"; shift 2 ;;
    -h|--help)
      sed -n '1,30p' "$0"; exit 0 ;;
    *)
      # Backward compatibility: bare positional arg = labeled CSV
      if [[ -z "$CSV" ]]; then CSV="$1"; shift; else shift; fi ;;
  esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"          # .../Claude/code
CLAUDE_ROOT="$(cd "$HERE/.." && pwd)"          # .../Claude
PROJ_ROOT="$(cd "$CLAUDE_ROOT/.." && pwd)"     # .../Final Project
cd "$HERE"

GMAIL="${GMAIL:-$CLAUDE_ROOT/Gmail}"
WORK_INSTR="$PROJ_ROOT/PULSE Work Instrcutions"  # note: existing folder name has typo

# ---- 1) ingest emails ------------------------------------------------
if [[ -z "$CSV" ]]; then
  if [[ -d "$GMAIL" ]]; then
    echo "[1/6] Ingesting emails from $GMAIL ..."
    python3 ingest_emails.py "$GMAIL"
    CSV="$HERE/emails_labeled.csv"
  else
    echo "[1/6] No Gmail folder at $GMAIL — using existing emails_labeled.csv"
    CSV="$HERE/emails_labeled.csv"
  fi
else
  echo "[1/6] Using supplied CSV: $CSV"
fi

# ---- 2) re-ingest work instructions ---------------------------------
if [[ -d "$WORK_INSTR" ]]; then
  echo "[2/6] Re-ingesting work instructions ..."
  python3 ingest_docs.py "$WORK_INSTR"
else
  echo "[2/6] No Work Instructions folder — keeping existing knowledge_base.json"
fi

# ---- 3) train --------------------------------------------------------
echo "[3/6] Training MLP on $CSV (blends with synthetic if small) ..."
python3 model.py --csv "$CSV"

# ---- 4) compare aggregator vs. MLP -----------------------------------
echo "[4/6] Running aggregator vs. MLP comparison ..."
python3 aggregator.py --eval --csv "$CSV"

# ---- 5) rebuild paper ------------------------------------------------
BUILD_SCRIPT="$CLAUDE_ROOT/build_paper.py"
echo "[5/6] Regenerating report .docx + PDF ..."
if [[ -f "$BUILD_SCRIPT" ]]; then
  python3 "$BUILD_SCRIPT"
else
  echo "  build_paper.py not found at $BUILD_SCRIPT — skipping .docx regen"
fi

if command -v soffice >/dev/null 2>&1; then
  soffice --headless --convert-to pdf \
    "$CLAUDE_ROOT/PULSE_Final_Report_Sterling_Douglass.docx" \
    --outdir "$CLAUDE_ROOT" >/dev/null
else
  echo "  (LibreOffice not on PATH — open the .docx in Word and Save as PDF.)"
fi

# ---- 6) repack zip ---------------------------------------------------
echo "[6/6] Repacking submission zip ..."
ZIPDIR="$CLAUDE_ROOT/Sterling_Douglass_1225880671_FSE560_Final_Project"
rm -rf "$ZIPDIR" 2>/dev/null || true
mkdir -p "$ZIPDIR"
cp "$HERE/model.py" "$HERE/aggregator.py" "$HERE/data_loader.py" \
   "$HERE/ingest_docs.py" "$HERE/ingest_emails.py" \
   "$HERE/draw_architecture.py" "$HERE/README.md" \
   "$HERE/rebuild_with_real_data.sh" "$ZIPDIR/" 2>/dev/null || true
cp "$CLAUDE_ROOT/PULSE_Final_Report_Sterling_Douglass.pdf" \
   "$ZIPDIR/" 2>/dev/null || true
( cd "$CLAUDE_ROOT" && python3 -c "
import shutil
shutil.make_archive('Sterling_Douglass_1225880671_FSE560_Final_Project',
                    'zip', '.', 'Sterling_Douglass_1225880671_FSE560_Final_Project')
" )

echo
echo "Done. Final artifacts:"
ls -la "$CLAUDE_ROOT/PULSE_Final_Report_Sterling_Douglass.pdf" \
       "$CLAUDE_ROOT/Sterling_Douglass_1225880671_FSE560_Final_Project.zip" 2>/dev/null
