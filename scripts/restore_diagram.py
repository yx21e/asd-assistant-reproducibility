"""Restore the paper's nonnumerical vector diagram; do not claim a plot rerun."""
import argparse
import hashlib
import shutil
from pathlib import Path

from replay_paper_inputs import read, require

ROOT=Path(__file__).resolve().parents[1]


def restore(root,out):
    item=next(r for r in read(root/'paper_results/inventory.json')['items'] if r['id']=='main_figure_3')
    source=root/'paper_results/diagrams/system_overview.pdf'
    expected=item['assets'][0]['sha256']
    require(hashlib.sha256(source.read_bytes()).hexdigest()==expected,'Conceptual diagram differs from paper')
    out.mkdir(parents=True,exist_ok=False)
    target=out/'main_figure_3.pdf'
    shutil.copyfile(source,target)
    require(hashlib.sha256(target.read_bytes()).hexdigest()==expected,'Diagram copy verification failed')
    return {'asset_sha256':expected,'scope':'Exact retained vector asset; no numerical experiment or original drawing-script claim.'}


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(restore(ROOT,args.out)))
