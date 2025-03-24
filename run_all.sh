#!/bin/bash

# Define color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m' # pink
CYAN='\033[0;36m'
LIGHTGRAY='\033[0;37m'
DARKGRAY='\033[1;30m'
LIGHTRED='\033[1;31m'
LIGHTGREEN='\033[1;32m'
LIGHTYELLOW='\033[1;33m'
LIGHTBLUE='\033[1;34m'
LIGHTMAGENTA='\033[1;35m'
LIGHTCYAN='\033[1;36m'
WHITE='\033[1;37m'
NC='\033[0m' # No Color


# TODO
# Set up experiments
# clean up folders
# create folders

export LD_LIBRARY_PATH=$TORCH_LIB_PATH:$LD_LIBRARY_PATH

# python run_exp1_theory.py config/exps/build_spatialindex_example.json

# python run_exp2_application.py config/exps/build_spatialindex_example.json

python run_exp2_application.py config/exps/hudi_amazon_example.json
# python run_exp2_application.py config/exps/hudi_nyc_example.json
# python run_exp2_application.py config/exps/hudi_osm_example.json
# python run_exp2_application.py config/exps/hudi_tpch_example.json
