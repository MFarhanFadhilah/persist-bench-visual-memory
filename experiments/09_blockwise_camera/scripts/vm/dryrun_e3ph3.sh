#!/usr/bin/env bash
H=$HOME; cd $H/vmem-e3ph3 || exit 1; export PATH=$H/.local/bin:$PATH
for c in configs/e3p_h3.yaml configs/e3p_h3_s2.yaml; do
  python3 -m vmem.experiments.run --config $c --dry-run --set paths.recammaster_repo=$H/ReCamMaster \
    paths.models_root=$H/models paths.data_root=$H/data paths.persist_root=$H/persist paths.stage_root=$H/stage \
    paths.metrics_root=$H/stage/persistbench cases.table=$H/e3r_cases.csv 2>&1 | grep -v -i warn | tail -9
done
