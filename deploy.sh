#!/bin/sh
# Copy the web pages to northinglab.com/rainbow/ (the scene library is built on the server by tools/build_library.py).
set -e
cd "$(dirname "$0")"
rsync -av --chmod=F644 site/index.html site/view.html site/demo_buddhabrot.jpg site/demo_mandelbrot.jpg dreamhost:northinglab.com/rainbow/
