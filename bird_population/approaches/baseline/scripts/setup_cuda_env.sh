# Source this to put the venv's bundled NVIDIA libs on LD_LIBRARY_PATH so
# TensorFlow finds them on GPU.
#
# NOTE: torch ships a CUDA-13 lib bundle under nvidia/cu13/, tensorflow[and-cuda]
# a CUDA-12 one under nvidia/<pkg>/lib. Both provide libcudnn.so.9; if the cu13
# copy wins, it shadows TF's cu12 cuDNN and PERCH inference dies with
# "Autotuner could not find any supported configs ... DEVICE_TYPE_INVALID".
# Hence the cu13 subtree is excluded — torch finds its own libs via RPATH.
: "${BASELINE_VENV:?set BASELINE_VENV to the venv holding aria-inference}"
NVIDIA_BASE="$("$BASELINE_VENV/bin/python" -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__))')"
NEW_PATHS=$(find "$NVIDIA_BASE" -maxdepth 3 -name 'lib' -type d | grep -v '/cu13/' | paste -sd:)
export LD_LIBRARY_PATH="$NEW_PATHS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
