import csv, json, random, re
from pathlib import Path
random.seed(42)
TOPK=5; SAMPLE_CASES=120
EVID=Path('llama_evidence_E_processed_relation_v6.jsonl')
GENS={k:Path(f'llama_rag_generation_relation_v6_concise_evidence_{k}.jsonl') for k in range(1,6)}

def read_jsonl(p):
    rows=[]
    with p.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows

def clean(s,n=1000): return re.sub(r'\s+',' ',str(s or '')).strip()[:n]
def gate(q):
    q=str(q).lower(); pats=['abbreviation','acronym','expanded form','stands for','stand for','named entit','ner','simplify','paraphrase','extract']
    return 'direct_extraction' if any(p in q for p in pats) else 'clinical_rag'
def year(ev):
    raw=' '.join(str(v) for k,v in ev.items() if any(x in k.lower() for x in ('date','year','pub')))
    m=re.search(r'(19|20)\d{2}', raw); return m.group(0) if m else ''
def fnum(x):
    try: return round(float(x),4)
    except Exception: return ''
def relation(ev): return ev.get('relation_v6_label') or ev.get('case_relation_v6') or ev.get('comparison_result') or ''
def role(ev): return ev.get('relation_v6_role') or ''

evid_rows=read_jsonl(EVID); gens={k:read_jsonl(p) for k,p in GENS.items() if p.exists()}
clinical=[i for i,r in enumerate(evid_rows) if gate(r.get('question',''))=='clinical_rag']
direct=[i for i,r in enumerate(evid_rows) if gate(r.get('question',''))=='direct_extraction']
sel=sorted(set(random.sample(clinical,min(70,len(clinical)))+random.sample(direct,min(50,len(direct)))))[:SAMPLE_CASES]

with open('manual_review_relation_v6_case_summary_v2.csv','w',newline='',encoding='utf-8-sig') as f:
    fields=['case_index','task_subgroup','question','gold_answer','prediction_v6_k5','top5_evidence_titles','top5_relation_labels','top5_roles','case_answer_correctness_0_1_2','case_evidence_overall_useful_0_1_2','case_notes']
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for i in sel:
        row=evid_rows[i]; evs=row.get('retrieved_info',[])[:TOPK]; gen=gens.get(5,[{}]*len(evid_rows))[i]
        w.writerow({
            'case_index':i,'task_subgroup':gate(row.get('question','')),'question':clean(row.get('question',''),1800),
            'gold_answer':clean(row.get('answer') or gen.get('gold_answer',''),700),'prediction_v6_k5':clean(gen.get('prediction',''),900),
            'top5_evidence_titles':' || '.join(clean(ev.get('article_title',''),180) for ev in evs),
            'top5_relation_labels':' || '.join(str(relation(ev)) for ev in evs),
            'top5_roles':' || '.join(str(role(ev)) for ev in evs),
            'case_answer_correctness_0_1_2':'','case_evidence_overall_useful_0_1_2':'','case_notes':''})

with open('manual_review_relation_v6_evidence_detail_v2.csv','w',newline='',encoding='utf-8-sig') as f:
    fields=['case_index','task_subgroup','evidence_rank','article_title','abstract_text','publication_type','publication_year','relation_label','selection_role','pico_similarity_auto','relation_score_auto','reliability_score','final_score','level_score','manual_pico_match_0_1_2','manual_study_quality_0_1_2','manual_conclusion_consistency_-1_0_1','manual_applicability_0_1_2','manual_keep_as_evidence_yes_no','manual_notes']
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for i in sel:
        row=evid_rows[i]
        for rank,ev in enumerate(row.get('retrieved_info',[])[:TOPK],1):
            w.writerow({'case_index':i,'task_subgroup':gate(row.get('question','')),'evidence_rank':rank,
                'article_title':clean(ev.get('article_title',''),260),'abstract_text':clean(ev.get('abstract_text',''),1400),
                'publication_type':clean(ev.get('publication_type',''),180),'publication_year':year(ev),'relation_label':relation(ev),'selection_role':role(ev),
                'pico_similarity_auto':fnum(ev.get('relation_v6_pico_similarity')),'relation_score_auto':fnum(ev.get('relation_v6_score')),
                'reliability_score':fnum(ev.get('reliability_score')),'final_score':fnum(ev.get('final_score')),'level_score':fnum(ev.get('level_score')),
                'manual_pico_match_0_1_2':'','manual_study_quality_0_1_2':'','manual_conclusion_consistency_-1_0_1':'','manual_applicability_0_1_2':'','manual_keep_as_evidence_yes_no':'','manual_notes':''})

with open('manual_review_relation_v6_prediction_by_k_v2.csv','w',newline='',encoding='utf-8-sig') as f:
    fields=['case_index','task_subgroup','question','gold_answer']+[f'prediction_k{k}' for k in range(1,6)]
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for i in sel:
        row=evid_rows[i]; out={'case_index':i,'task_subgroup':gate(row.get('question','')),'question':clean(row.get('question',''),1200),'gold_answer':clean(row.get('answer',''),700)}
        for k in range(1,6): out[f'prediction_k{k}']=clean(gens.get(k,[{}]*len(evid_rows))[i].get('prediction',''),700)
        w.writerow(out)
print('done v2 tables', len(sel))
