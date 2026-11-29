"""Exact retained scoring function; only unrelated workflow imports are omitted."""
import numpy as np


def score_answer(ev, task, query, answer, contexts, embedder):
    empty = {'faithfulness': None, 'ar': None, 'ar_without_question_lead': None,
             'equal_unit_faithfulness': None, 'G': None, 'S': None, 'unit_diagnostics': []}
    if not answer:
        return empty
    mode = 'default' if task == 'task2' else 'task3_evidence_weighted'
    body = ev.answer_body_for_relevance(task, answer)
    result = dict(empty, faithfulness=ev.faithfulness_score(task, answer, contexts, embedder, mode=mode),
                  ar=ev.answer_relevance(query, body, embedder, task=task, mode=task + '_question_lead'))
    lead = ev.extract_question_lead(body)
    nolead = ev._norm_space(body).replace(lead, '', 1) if lead else body
    result['ar_without_question_lead'] = ev.answer_relevance(query, nolead, embedder)
    units = ev.split_task_units(task, answer, mode=mode)
    if units and contexts:
        ue, ce = ev.encode_texts(embedder, units), ev.encode_texts(embedder, contexts)
        ground = np.asarray([ev.grounded_token_ratio(u, contexts) for u in units])
        similarity = np.clip(ue @ ce.T, 0, 1).max(axis=1)
        weights = [ev.task3_unit_weight(u) if task == 'task3' else 1 for u in units]
        result.update(G=float(np.average(ground, weights=weights)), S=float(np.average(similarity, weights=weights)),
                      equal_unit_faithfulness=float(np.mean(.55 * ground + .45 * similarity)))
        result['unit_diagnostics'] = [{'text': u, 'ground': float(g), 'similarity': float(s),
            'weight': float(w), 'proxy_score': float(.55*g+.45*s)} for u,g,s,w in zip(units,ground,similarity,weights)]
    return result
