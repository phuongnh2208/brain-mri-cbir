"""Verify each morphology result against a replay from the cached embeddings."""
import argparse
import json
import yaml

from .morphology_lock import CFG, result_dir
from .morphology_audit import check_run, reference, compare_files


def check(path,cfg):
    run=json.loads((path/"run.json").read_text())
    check_run(cfg,run,path.name=="train_smoke")
    tables=reference(path,cfg,run)
    compare_files(path,tables)
    print(f"OK: {len(tables[0])} query metrics rows, {len(tables[1])} summaries, {len(tables[2])} example ranks")


def output_path():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["smoke","val"],default="smoke")
    args=ap.parse_args()
    cfg=yaml.safe_load(CFG.read_text())
    return result_dir(cfg,args.split=="smoke"),cfg


if __name__=="__main__":
    check(*output_path())
