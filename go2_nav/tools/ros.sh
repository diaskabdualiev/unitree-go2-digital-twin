#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # repository root
cd $ROOT; source go2_nav/env.sh; export ROS_DOMAIN_ID=7
"$@"
