# Locations shared by the artifact's shell scripts (see paths.py for the meaning of each).
: "${DATA_DIR:=/data}"
: "${REORD_DIR:=$DATA_DIR/louvain}"
: "${BUILD_DIR:=/opt/cobra/h100/build}"
: "${COBRA_CALIB:=/opt/cobra/configs/h100nvl/cobra_calib.conf}"
: "${OUT_DIR:=/results}"
export DATA_DIR REORD_DIR BUILD_DIR COBRA_CALIB OUT_DIR
