"""Run one paper-indexed verification; fail closed unless coverage is complete."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from replay_paper_inputs import read, require

ROOT = Path(__file__).resolve().parents[1]


def verify_manifest(root):
    manifest = read(root/'MANIFEST.json')['files_sha256']
    for path in (root/'paper_results').rglob('*'):
        if path.is_file():
            require(path.relative_to(root).as_posix() in manifest, 'Unmanifested paper input')
    for name in ('scripts/reproduce_paper.py','scripts/replay_paper_inputs.py','tests/test_paper_replay.py'):
        require(name in manifest, 'Unmanifested verification code')
    for name, digest in manifest.items():
        path = (root/name).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file(), 'Missing/unsafe file: '+name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Changed file: '+name)
    return len(manifest)


def data_numbers(rows):
    result = []
    for row in rows:
        values = []
        for cell in row:
            cell = cell.replace('{,}', '').replace(',', '').replace('$', '').strip()
            if re.match(r'^(?:[+-]?\d|\\meanstd\{)', cell):
                values.extend(re.findall(r'[+-]?\d+(?:\.\d+)?', cell))
        if values:
            result.append(values)
    return result


def tex_rows(path):
    return [[c.strip() for c in line.strip().removesuffix(r'\\').split('&')]
            for line in path.read_text(encoding='utf-8').splitlines()
            if line.rstrip().endswith(r'\\') and '&' in line
            and not line.lstrip().startswith((r'\textbf', r'\multicolumn', '&'))]


def validate_inventory(inventory):
    items = inventory['items']
    require(len(items) == 44, 'Current paper must have 44 indexed items')
    require(len({r['id'] for r in items}) == len(items), 'Duplicate inventory IDs')
    require(len({r['label'] for r in items}) == len(items), 'Duplicate paper labels')
    for doc, kind, n in [('main','table',3),('main','figure',3),('supplement','table',36),('supplement','figure',2)]:
        require({r['number'] for r in items if r['document']==doc and r['kind']==kind} == set(range(1,n+1)), 'Missing paper item '+doc+kind)
    return items


def parity(root, inventory, source_results):
    checked = []
    mapping = {'main_table_2':'main_table_2','supplement_table_26':'supplement_table_26',
               'supplement_table_27':'supplement_table_27','supplement_table_28':'supplement_table_28'}
    for item in validate_inventory(inventory):
        if item['kind'] != 'table':
            continue
        reference = item.get('retained_table')
        if reference:
            require(data_numbers(tex_rows(root/reference)) == data_numbers(item['expected_rows']), 'Current-paper parity: '+item['id'])
            checked.append(item['id'])
        elif item['id'] in mapping:
            actual = source_results[mapping[item['id']]]
            if item['id'] == 'main_table_2':
                actual = [r[1:] for r in actual]  # Main table uses task subheadings.
            require(data_numbers(actual) == data_numbers(item['expected_rows']), 'Current-paper comparison: '+item['id'])
            checked.append(item['id'])
    return checked


def unresolved(inventory, checked, rendered):
    gaps = []
    for item in validate_inventory(inventory):
        if item['kind'] == 'table':
            if item['replay_scope'] == 'qualitative_taxonomy':
                continue
            if item['id'] not in checked:
                gaps.append({'item':item['id'],'reason':item['coverage_note'] or item['replay_scope']})
        elif not rendered:
            gaps.append({'item':item['id'],'reason':'Rendering was not requested in this run.'})
    if not inventory.get('numerical_prose_fully_verified'):
        gaps.append({'item':'numerical_prose','reason':'Not every numeric statement has an executable claim-to-input mapping.'})
    gaps.append({'item':'end_to_end','reason':'Not all answer/context, model/index and original execution assets are publicly supplied. Numeric replay and the reviewed text subset are not whole-paper rescoring or fresh model execution.'})
    return gaps


def run(root, out, render=False, tests=True):
    out = out.resolve()
    require(not out.exists(), 'Choose a new output directory; previous verification logs are preserved.')
    require(not out.is_relative_to(root/'paper_results'), 'Output must not overwrite release inputs.')
    require(not out.is_relative_to(root/'.git'), 'Output must not be inside Git metadata.')
    count = verify_manifest(root)
    inventory = read(root/'paper_results/inventory.json')
    validate_inventory(inventory)
    out.mkdir(parents=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', MPLCONFIGDIR=str(out/'matplotlib'))
    commands = [('manuscript_bindings',[str(root/'scripts/verify_manuscript_alignment.py'),'--out',str(out/'manuscript_bindings')]),
                ('retrieval_controls',[str(root/'scripts/reproduce.py')]),
                ('source_bound_comparison',[str(root/'prospective_20261126/scripts/reproduce.py'),'--output',str(out/'source_bound')]),
                ('structured_lookup_and_evidence_settings',[str(root/'scripts/replay_paper_inputs.py'),'--out',str(out/'paper_inputs')]),
                ('overlap_and_configuration',[str(root/'scripts/replay_overlap_and_configuration.py'),'--out',str(out/'overlap_and_configuration')]),
                ('numerical_prose',[str(root/'scripts/replay_result_claims.py'),'--source-results',str(out/'source_bound'),
                    '--lookup-results',str(out/'paper_inputs'),'--out',str(out/'numerical_prose')]),
                ('narrative_records',[str(root/'scripts/replay_narrative_records.py'),'--out',str(out/'narrative_records')]),
                ('method_records',[str(root/'scripts/replay_method_records.py'),'--out',str(out/'method_records')]),
                ('expert_assessment',[str(root/'scripts/replay_expert_assessment.py'),'--out',str(out/'expert_assessment')]),
                ('prose_coverage',[str(root/'scripts/verify_prose_coverage.py'),'--results',str(out/'numerical_prose'),
                    '--records',str(out/'narrative_records'),'--methods',str(out/'method_records'),
                    '--experts',str(out/'expert_assessment'),'--out',str(out/'prose_coverage')]),
                ('text_distribution',[str(root/'scripts/verify_text_release.py')]),
                ('matched_text_distribution',[str(root/'scripts/verify_matched_release.py')]),
                ('development_text_distribution',[str(root/'scripts/verify_development_release.py')]),
                ('settings_text_distribution',[str(root/'scripts/verify_settings_release.py')]),
                ('synthesis_bank_distribution',[str(root/'scripts/verify_bank_release.py')]),
                ('additional_development_distribution',[str(root/'scripts/verify_additional_development_release.py')]),
                ('new_question_distribution',[str(root/'scripts/verify_new_question_release.py')]),
                ('external_direct_distribution',[str(root/'scripts/verify_external_direct_release.py')]),
                ('external_task1_text',[str(root/'scripts/rescore_external_task1.py'),'--out',str(out/'external_task1')])]
    if tests:
        commands.extend([
            ('source_bound_tests',['-m','unittest','discover','-s',str(root/'prospective_20261126/tests'),'-v']),
            ('paper_entry_tests',['-m','unittest','discover','-s',str(root/'tests'),'-v'])])
    if render:
        commands.extend([
            ('topic_and_sensitivity_figures',[str(root/'scripts/render_historical_figures.py'),'--out',str(out/'figures/topic_and_sensitivity')]),
            ('scorecard_figure',[str(root/'scripts/render_combined_results.py'),'--out',str(out/'figures/scorecard')]),
            ('conceptual_diagram_asset',[str(root/'scripts/restore_diagram.py'),'--out',str(out/'figures/diagram')])])
    executed = []
    for name, args in commands:
        print('Running '+name, flush=True)
        proc = subprocess.run([sys.executable,'-B',*args],cwd=root,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (out/(name+'.log')).write_text(proc.stdout+proc.stderr,encoding='utf-8')
        executed.append({'name':name,'exit_code':proc.returncode,'log':name+'.log'})
        if proc.returncode:
            (out/'FAILURE.json').write_text(json.dumps({'passed':False,'commands':executed},indent=2),encoding='utf-8')
            raise RuntimeError(name+' failed; see '+str(out/(name+'.log')))
    checked = parity(root,inventory,read(out/'source_bound/tables.json'))
    # These two tables have independent record-based assertions in replay_paper_inputs.
    extras = read(out/'paper_inputs/RESULTS.json')
    require(extras['passed'], 'Paper input replay failed')
    checked += ['supplement_table_3','supplement_table_12']
    metadata = read(out/'overlap_and_configuration/RESULTS.json')
    require(metadata['passed'], 'Overlap/configuration replay failed')
    checked += metadata['tables_verified']
    expert = read(out/'expert_assessment/RESULTS.json')
    require(expert['passed'], 'Expert numerical replay failed')
    checked += expert['tables_verified']
    prose = read(out/'numerical_prose/RESULTS.json')
    require(prose['passed'], 'Prose assertion failed')
    narrative = read(out/'narrative_records/RESULTS.json')
    methods = read(out/'method_records/RESULTS.json')
    prose_coverage = read(out/'prose_coverage/RESULTS.json')
    require(narrative['passed'] and methods['passed'] and prose_coverage['passed'], 'Narrative record/coverage checks failed')
    gaps = unresolved(inventory, checked, render)
    report = {'available_checks_passed':True,'full_paper_complete':not gaps,'manifest_files':count,
              'indexed_items':len(inventory['items']),'table_assertions_passed':sorted(set(checked)),
              'expert_assessment':expert,
              'task1_rows':extras['task1']['records'],'evidence_settings_configurations':len(extras['evidence_settings']),
              'source_bound_check':read(out/'source_bound/VERIFICATION.json'),
              'prose_assertions_passed':prose['count'],
              'narrative_record_assertions_passed':narrative['count'],
              'method_record_assertions_passed':methods['count'],
              'all_narrative_assertions_passed':prose['count']+narrative['count']+methods['count']+expert['count'],
              'prose_coverage':prose_coverage,
              'configuration_record_tables':['supplement_table_4','supplement_table_5'],
              'commands':executed,'gaps':gaps,'raw_text_rescoring':False,'fresh_model_execution':False,
              'paid_calls':0,'network_calls_in_replay':0,'figure_pixel_identity_claimed':False}
    report['conceptual_diagram_scope'] = 'Exact retained vector asset, not a regenerated numerical plot.'
    (out/'REPORT.json').write_text(json.dumps(report,indent=2)+chr(10),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--available-only',action='store_true',help='Run available checks without claiming full-paper coverage.')
    args=parser.parse_args()
    report=run(ROOT,args.out,render=args.render)
    print(json.dumps({'available_checks_passed':True,'full_paper_complete':report['full_paper_complete'],
                     'table_assertions_passed':len(report['table_assertions_passed']),'open_items':report['gaps']},indent=2))
    if not args.available_only and not report['full_paper_complete']:
        raise SystemExit('Full-paper gate failed. Read REPORT.json; incomplete coverage is never a successful full-paper result.')


if __name__ == '__main__':
    main()
