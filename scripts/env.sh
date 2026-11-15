# Locations shared by the artifact's shell scripts (see paths.py for the meaning of each).
: "${DATA_DIR:=/data}"
: "${GPU_TAG:=h100nvl}"          # h100nvl or a100: picks configs/<tag>/ and expected/<tag>/
# The A100's calibration gives Products a different Louvain ordering (Sec. 9 of the README);
# louvain_a100/ holds it, and links to louvain/ for the seven graphs whose ordering is the same.
if [ "$GPU_TAG" = a100 ]; then : "${REORD_DIR:=$DATA_DIR/louvain_a100}"; else : "${REORD_DIR:=$DATA_DIR/louvain}"; fi
: "${BUILD_DIR:=/opt/cobra/build}"
: "${COBRA_CALIB:=/opt/cobra/configs/$GPU_TAG/cobra_calib.conf}"
: "${OUT_DIR:=/results}"
export GPU_TAG DATA_DIR REORD_DIR BUILD_DIR COBRA_CALIB OUT_DIR
