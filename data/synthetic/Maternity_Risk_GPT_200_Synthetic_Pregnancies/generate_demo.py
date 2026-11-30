"""Reproducible mock agent fixtures. Standard library only; no patient data or APIs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUTCOMES = ['gdm', 'preeclampsia', 'emergency_cesarean', 'lga_macrosomia']
HISTORY = ['assisted_reproduction', 'chronic_hypertension', 'pregestational_diabetes', 'prediabetes_history', 'pcos_history', 'chronic_kidney_disease', 'autoimmune_disease', 'family_history_diabetes', 'family_history_preeclampsia', 'prior_bariatric_surgery', 'prior_gdm', 'prior_preeclampsia', 'prior_cesarean', 'prior_macrosomic_infant', 'prior_preterm_delivery', 'prior_stillbirth']
LAB_UNITS = {'glucose_challenge_50g_1h':'mg/dL', 'ogtt_fasting':'mg/dL', 'ogtt_1h':'mg/dL', 'ogtt_2h':'mg/dL', 'ogtt_3h':'mg/dL', 'hba1c':'%', 'fasting_glucose':'mg/dL', 'platelet_count':'10^9/L', 'serum_creatinine':'mg/dL', 'ast':'U/L', 'alt':'U/L', 'urine_protein_creatinine_ratio':'mg/mg', 'hemoglobin':'g/dL', 'estimated_fetal_weight_g':'g', 'estimated_fetal_weight_percentile':'percentile', 'abdominal_circumference_percentile':'percentile', 'amniotic_fluid_index_cm':'cm', 'fetal_presentation':'—', 'placental_location':'—'}

def iso(t):
    return t.isoformat().replace('+00:00', 'Z') if t is not None else None

def dt(s):
    return datetime.fromisoformat(s.replace('Z','+00:00')) if s else None

def clip(v, lo, hi):
    return max(lo, min(hi, v))

def dump_csv(path, records, columns):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='raise')
        w.writeheader()
        w.writerows(records)

def parse_dictionary(source):
    with source.open(encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    # Library sheet extraction includes its row index as the first column.
    clean = [{k:v for k,v in r.items() if k!='2'} for r in records]
    assert len(clean) == 156, f'Unexpected dictionary row count: {len(clean)}'
    schema = defaultdict(list)
    for r in clean:
        schema[r['Table / entity']].append(r['Field / code'])
    return clean, dict(schema)

def score_features(x, outcome):
    """Hand-authored additive logit score, not a trained NN or computed SHAP."""
    def val(k, default=0):
        return x.get(k) if x.get(k) is not None else default
    common = {'prepregnancy_bmi': (val('prepregnancy_bmi',30)-30)*0.055,
              'maternal_age_years': (val('maternal_age_years',30)-30)*0.025,
              'gestational_age_days': (val('gestational_age_days',196)-224)*0.006}
    if outcome=='gdm':
        base=-1.65
        common.update({'fasting_glucose': (val('fasting_glucose',85)-85)*0.045,
          'glucose_challenge_50g_1h': (val('glucose_challenge_50g_1h',110)-110)*0.008,
          'family_history_diabetes': val('family_history_diabetes')*0.26,
          'prior_gdm': val('prior_gdm')*0.36,
          'pcos_history': val('pcos_history')*0.20,
          'prediabetes_history': val('prediabetes_history')*0.22,
          'gestational_weight_gain_kg': (val('gestational_weight_gain_kg',7)-7)*0.025,
          'hba1c': (val('hba1c',5.2)-5.2)*0.25})
    elif outcome=='preeclampsia':
        base=-1.65
        common.update({'systolic_bp_mm_hg': (val('systolic_bp_mm_hg',112)-112)*0.045,
          'diastolic_bp_mm_hg': (val('diastolic_bp_mm_hg',70)-70)*0.025,
          'systolic_bp_change_mm_hg': val('systolic_bp_change_mm_hg')*0.02,
          'chronic_hypertension': val('chronic_hypertension')*0.35,
          'prior_preeclampsia': val('prior_preeclampsia')*0.30,
          'urine_protein_creatinine_ratio': (val('urine_protein_creatinine_ratio',0.10)-0.10)*0.9,
          'platelet_count': (250-val('platelet_count',250))*0.003,
          'serum_creatinine': (val('serum_creatinine',0.6)-0.6)*0.35,
          'gestational_hypertension_known': val('gestational_hypertension_known')*0.18})
    elif outcome=='emergency_cesarean':
        base=-1.55
        common.update({'prior_cesarean': val('prior_cesarean')*0.95,
          'parity': (1-val('parity',1))*0.12,
          'fetal_presentation': 0.80 if val('fetal_presentation','unknown') in ['breech','transverse'] else -0.10,
          'estimated_fetal_weight_percentile': (val('estimated_fetal_weight_percentile',50)-50)*0.014,
          'systolic_bp_mm_hg': (val('systolic_bp_mm_hg',112)-112)*0.012,
          'gdm_known': val('gdm_known')*0.20,
          'preeclampsia_known': val('preeclampsia_known')*0.35,
          'gestational_weight_gain_kg': (val('gestational_weight_gain_kg',7)-7)*0.025})
    else:
        base=-1.70
        common.update({'estimated_fetal_weight_percentile': (val('estimated_fetal_weight_percentile',50)-50)*0.045,
          'abdominal_circumference_percentile': (val('abdominal_circumference_percentile',50)-50)*0.020,
          'fasting_glucose': (val('fasting_glucose',85)-85)*0.014,
          'gestational_weight_gain_kg': (val('gestational_weight_gain_kg',7)-7)*0.060,
          'prior_macrosomic_infant': val('prior_macrosomic_infant')*0.35,
          'gdm_known': val('gdm_known')*0.35,
          'pregestational_diabetes': val('pregestational_diabetes')*0.35})
    # Additive contribution per actual input. A missing raw value uses the explicit mock default.
    logit = base + sum(common.values())
    return 1/(1+math.exp(-logit)), base, common

def category(p, thresholds):
    return 'Low' if p<thresholds['low_upper'] else ('Medium' if p<thresholds['high_lower'] else 'High')

def generate(root: Path, config_path: Path, output: Path):
    cfg=json.loads(config_path.read_text())
    for bounds in cfg['risk_thresholds'].values():
        assert 0 <= bounds['low_upper'] < bounds['high_lower'] <= 1
    assert cfg['n_pregnancies']>=10
    rng=random.Random(cfg['seed'])
    age_bands=cfg['age_bands_years']
    ages=[(rng.randint(*age_bands[i%len(age_bands)]),i%len(age_bands)) for i in range(cfg['n_pregnancies'])]
    rng.shuffle(ages)
    dictionary,schema=parse_dictionary(root/'dictionary_source.csv')
    output.mkdir(parents=True,exist_ok=True)
    tables={k:[] for k in ['pregnancies','prenatal_visits','observations','feature_snapshot','outcome_events','training_labels','predictions']}
    shap=[]; payloads=[]; scenarios=[]; wide=[]; snapshot_sources=[]; coverage=Counter()
    for i in range(cfg['n_pregnancies']):
        pid=f'PT{i+1:05d}'; pg=f'PG{i+1:05d}'; scenario=cfg['scenario_cycle'][i%len(cfg['scenario_cycle'])]
        high=scenario in ['no_complications_high','multiple_complications']
        metabolic=high or scenario in ['gdm_early','gdm_late','lga_macrosomia','pregestational_diabetes']
        vascular=high or scenario in ['preeclampsia','multiple_complications']
        fetal=high or scenario in ['lga_macrosomia','multiple_complications']
        mechanical=high or scenario in ['emergency_cesarean','multiple_complications']
        low=scenario=='no_complications_low'
        # Two-year episode start range; final delivery follow-up extends beyond it.
        origin=datetime(2023,1,1,9,tzinfo=timezone.utc)+timedelta(days=round(i*730/max(1,cfg['n_pregnancies']-1)))
        age,age_band_index=ages[i]
        height=round(clip(rng.gauss(163,6),140,190),1)
        bmi=round(clip(rng.gauss(39 if metabolic else 31 if not low else 27,3),20,55),2)
        baseline_weight=round(bmi*(height/100)**2,3)
        grav=rng.randint(1,5); parity=rng.randint(0,grav-1)
        p={'patient_id':pid,'pregnancy_id':pg,'baseline_recorded_at':iso(origin+timedelta(days=56)),
           'pregnancy_start_date':origin.date().isoformat(),'maternal_age_years':age,'height_cm':height,
           'prepregnancy_weight_kg':baseline_weight,'prepregnancy_bmi':round(baseline_weight/(height/100)**2,2),
           'race':rng.choice(['White','Black','Asian','multiracial','other','unknown']),
           'ethnicity':rng.choice(['Hispanic/Latina','not Hispanic/Latina','unknown','declined']),
           'insurance_type':rng.choice(['commercial','Medicaid','uninsured','other','unknown']),
           'smoking_status_baseline':rng.choice(['never','never','former','current','unknown']),
           'gravidity':grav,'parity':parity,'fetus_count':1}
        for h in HISTORY:
            p[h]=int(rng.random()<(0.04 if low else 0.13))
        p['chronic_hypertension']=int(vascular and rng.random()<0.65)
        p['pregestational_diabetes']=int(scenario=='pregestational_diabetes')
        p['prediabetes_history']=int(metabolic and rng.random()<0.65)
        p['family_history_diabetes']=int(metabolic or rng.random()<0.15)
        p['pcos_history']=int(metabolic and rng.random()<0.40)
        for h in ['prior_gdm','prior_preeclampsia','prior_cesarean','prior_macrosomic_infant','prior_preterm_delivery','prior_stillbirth']:
            if parity==0:p[h]=0
        if mechanical:
            if parity==0:parity=1;grav=max(2,grav);p.update(parity=parity,gravidity=grav)
            p['prior_cesarean']=1
        p['prior_macrosomic_infant']=int(parity>0 and fetal)
        p['prior_gdm']=int(parity>0 and metabolic)
        p['prior_preeclampsia']=int(parity>0 and vascular)
        # Small unknown-history subset while keeping diabetes mask status known.
        if i%9==0:p['autoimmune_disease']=None
        tables['pregnancies'].append(p)
        delivery_days=rng.randint(266,280)
        delivery=origin+timedelta(days=delivery_days,hours=3)
        gdm_day=180 if scenario=='gdm_early' else 219 if scenario=='gdm_late' else 211 if scenario=='multiple_complications' else None
        pe_day=245 if scenario=='preeclampsia' else 241 if scenario=='multiple_complications' else None
        cs_positive=scenario in ['emergency_cesarean','multiple_complications']
        lga_positive=scenario in ['lga_macrosomia','multiple_complications']
        urgency=rng.choice(cfg['emergency_cs_categories']) if cs_positive else (4 if i%7==0 else 'not_cesarean')
        observed_bw=rng.randint(4100,4700) if lga_positive else rng.randint(2600,3900)
        bw_pct=round(rng.uniform(93,99) if lga_positive else rng.uniform(15,85),1)
        e={'pregnancy_id':pg,'outcome_definition_version':cfg['outcome_definition_version'],
           'delivery_at':iso(delivery),'delivery_gestational_age_days':delivery_days,'followup_complete':True,
           'last_followup_at':iso(delivery+timedelta(days=1)), 'cesarean_urgency_category':urgency,
           'birthweight_g':observed_bw,'birthweight_percentile':bw_pct,
           'infant_sex_at_birth':rng.choice(['female','male']), 'birthweight_chart_version':cfg['growth_chart_version']}
        event_times={'gdm':origin+timedelta(days=gdm_day,hours=2) if gdm_day else None,
                     'preeclampsia':origin+timedelta(days=pe_day,hours=2) if pe_day else None,
                     'emergency_cesarean':delivery if cs_positive else None,
                     'lga_macrosomia':delivery if lga_positive else None}
        for o,t in event_times.items():e.update({o+'_occurred':int(t is not None),o+'_event_at':iso(t),o+'_recorded_at':iso(t+timedelta(minutes=10)) if t else None})
        tables['outcome_events'].append(e)
        scenarios.append({'patient_id':pid,'pregnancy_id':pg,'demo_scenario':scenario,
                          'age_band_years':f'{age_bands[age_band_index][0]}–{age_bands[age_band_index][1]}',
                          'no_target_complications':int(not any(e[o+'_occurred'] for o in OUTCOMES)),
                          'fixture_only_not_an_input':True})
        obs=[]; prior_visits=[]; us_history=[]; visit_count=0
        # Patient-specific correlated trajectories with observation noise.
        gain_rate=rng.uniform(0.30,0.44) if fetal else rng.uniform(0.16,0.28)
        fasting_baseline=rng.uniform(107,119) if metabolic else rng.uniform(75,91)
        sbp_baseline=rng.uniform(128,140) if vascular else rng.uniform(103,121)
        for j,scheduled in enumerate(cfg['visit_days']):
            day=scheduled if scheduled==196 else scheduled+rng.randint(-2,2)
            if day>=delivery_days:continue
            visit_count+=1;vid=f'{pg}_V{visit_count:02d}'
            started=origin+timedelta(days=day); cutoff=started+timedelta(minutes=40)
            gdm_known=int(e['gdm_recorded_at'] is not None and dt(e['gdm_recorded_at'])<=cutoff)
            pe_known=int(e['preeclampsia_recorded_at'] is not None and dt(e['preeclampsia_recorded_at'])<=cutoff)
            gain=round(gain_rate*max(0,day/7-10)+rng.gauss(0,0.35),3)
            weight=round(baseline_weight+gain,3)
            sbp=round(clip(sbp_baseline+(0.65 if vascular else 0.07)*max(0,day/7-24)+rng.gauss(0,2.5),85,190),1)
            dbp=round(clip(67+(sbp-112)*0.45+rng.gauss(0,2),45,120),1)
            v={'visit_id':vid,'pregnancy_id':pg,'visit_started_at':iso(started),'feature_cutoff_at':iso(cutoff),
               'gestational_age_days':day,'gestational_age_weeks':round(day/7,3),'current_weight_kg':weight,
               'gestational_weight_gain_kg':gain,'current_bmi':round(weight/(height/100)**2,2),
               'systolic_bp_mm_hg':sbp,'diastolic_bp_mm_hg':dbp,'mean_arterial_pressure_mm_hg':round((sbp+2*dbp)/3,3),
               'heart_rate_bpm':round(clip(rng.gauss(85,8),50,140),1),'smoking_status_current':p['smoking_status_baseline'],
               'gdm_known':gdm_known,'preeclampsia_known':pe_known,'gestational_hypertension_known':int(vascular and day>=210),
               'insulin_active':int((gdm_known or p['pregestational_diabetes']) and day>=210 and metabolic),
               'antihypertensive_active':int(p['chronic_hypertension'] or pe_known),
               'low_dose_aspirin_active':int(vascular and day>=84),'nutrition_counseling_received':int(day>=168 and metabolic),
               'planned_cesarean_current':int(urgency==4 and day>=238)}
            if j>0 and i%13==0 and j==6:
                for key in ['current_weight_kg','gestational_weight_gain_kg','current_bmi']:v[key]=None
            tables['prenatal_visits'].append(v)
            panel=f'{vid}_PANEL'
            def observe(code,value,is_us=False,protocol='not_applicable',delay=None):
                measured=started+timedelta(minutes=20)
                available=measured+timedelta(minutes=10) if is_us else measured+timedelta(hours=delay if delay is not None else rng.randint(8,40))
                missing='unavailable' if rng.random()<0.025 else None
                record={'observation_id':f'OBS{len(tables["observations"])+1:07d}','pregnancy_id':pg,'visit_id':vid,
                        'observation_code':code,'test_panel_id':panel+('_US' if is_us else '_LAB'),
                        'ordered_at':iso(started-timedelta(hours=1)), 'measured_at':iso(measured),'available_at':iso(available),
                        'value_numeric':None if isinstance(value,str) or missing else round(value,3),
                        'value_text':value if isinstance(value,str) and not missing else None,
                        'unit':LAB_UNITS[code],'missing_reason':missing,'ogtt_protocol':protocol}
                obs.append(record);tables['observations'].append(record)
            # Labs exist at selected encounters, not every visit. Current delayed results are excluded at scoring.
            if j in [0,2] or (day>=196 and (metabolic or vascular or rng.random()<0.25)):
                fasting=clip(fasting_baseline+max(0,day/7-24)*(0.55 if metabolic else 0.05)+rng.gauss(0,3),55,200)
                for code,value in [('fasting_glucose',fasting),('hba1c',clip(4.7+(fasting-75)*0.025,4,10)),
                                   ('hemoglobin',clip(rng.gauss(11.8,0.7),8,15))]:observe(code,value)
            if j==2:
                observe('glucose_challenge_50g_1h',clip(100+(fasting_baseline-80)*2.0+rng.gauss(0,8),70,260))
            if j==3 and metabolic:
                # Demonstration panel only. Not used to clinically adjudicate fixture diagnoses.
                for code,val in [('ogtt_fasting',fasting_baseline),('ogtt_1h',fasting_baseline+90),('ogtt_2h',fasting_baseline+55),('ogtt_3h',fasting_baseline+20)]:observe(code,val,protocol='100g_3h')
            if j in [0,2] or (day>=196 and (vascular or rng.random()<0.20)):
                for code,value in [('platelet_count',clip(270-(sbp-112)*2+rng.gauss(0,15),60,450)),
                  ('serum_creatinine',clip(0.55+(sbp-112)*0.005+rng.gauss(0,0.04),0.3,2)),
                  ('ast',clip(18+(sbp-112)*0.45+rng.gauss(0,3),8,180)),
                  ('alt',clip(16+(sbp-112)*0.40+rng.gauss(0,3),5,180)),
                  ('urine_protein_creatinine_ratio',clip(0.06+max(0,sbp-125)*0.009+rng.gauss(0,0.02),0.02,3))]:observe(code,value)
            if j==1 or day==196 or (day>=224 and (fetal or mechanical or rng.random()<0.40)):
                pct=clip((88 if fetal else 50)+max(0,day/7-28)*(0.70 if fetal else 0.05)+rng.gauss(0,3),5,99)
                # Simple mock growth curve; not a clinical chart or percentile calculation.
                grams=max(120,0.12*(day/7)**3)*(1+(pct-50)/250)
                for code,value in [('estimated_fetal_weight_g',grams),('estimated_fetal_weight_percentile',pct),
                  ('abdominal_circumference_percentile',clip(pct+rng.gauss(0,3),1,99)),('amniotic_fluid_index_cm',clip(rng.gauss(16 if fetal else 12,2),2,35)),
                  ('fetal_presentation','breech' if mechanical and day>=196 else 'cephalic'),
                  ('placental_location',rng.choice(['anterior','posterior','fundal']))]:observe(code,value,is_us=True)
            # Freeze latest as-of results for every code. No future lab value is carried backwards.
            latest={}
            missing_reasons={}
            for code in LAB_UNITS:
                max_age=cfg['latest_ultrasound_max_age_days'] if code in ['estimated_fetal_weight_g','estimated_fetal_weight_percentile','abdominal_circumference_percentile','amniotic_fluid_index_cm','fetal_presentation','placental_location'] else cfg['latest_lab_max_age_days']
                candidates=[o for o in obs if o['observation_code']==code and dt(o['available_at'])<=cutoff and (cutoff-dt(o['measured_at'])).total_seconds()/86400<=max_age and o['missing_reason'] is None]
                selected=max(candidates,key=lambda o:dt(o['measured_at'])) if candidates else None
                latest[code]=selected
                missing_reasons[code]=None if selected else ('pending' if any(o['observation_code']==code and dt(o['available_at'])>cutoff for o in obs) else 'unavailable' if any(o['observation_code']==code for o in obs) else 'not_ordered')
            snap={**p,**v,'feature_snapshot_id':f'SNAP_{vid}','feature_schema_version':'DEMO_dictionary_v1'}
            for code,o in latest.items():
                snap[code]=o['value_numeric'] if o and o['value_numeric'] is not None else o['value_text'] if o else None
                if o:coverage[code]+=1
                snapshot_sources.append({'feature_snapshot_id':snap['feature_snapshot_id'],'feature_name':code,'observation_id':o['observation_id'] if o else None,
                                         'measured_at':o['measured_at'] if o else None,'available_at':o['available_at'] if o else None,'missing_reason':missing_reasons[code]})
            prev=prior_visits[-1] if prior_visits else None
            for f in ['systolic','diastolic']:
                snap[f+'_bp_change_mm_hg']=round(v[f+'_bp_mm_hg']-prev[f+'_bp_mm_hg'],3) if prev else None
            history=[q for q in prior_visits+[v] if day-q['gestational_age_days']<=cfg['trend_window_days']]
            xs=[q['gestational_age_days']/7 for q in history]; ys=[q['systolic_bp_mm_hg'] for q in history]
            xm=sum(xs)/len(xs); ym=sum(ys)/len(ys); denom=sum((z-xm)**2 for z in xs)
            snap['systolic_bp_slope_mm_hg_per_week']=round(sum((a-xm)*(b-ym) for a,b in zip(xs,ys))/denom,4) if denom else None
            snap['max_systolic_bp_to_date_mm_hg']=max(q['systolic_bp_mm_hg'] for q in prior_visits+[v])
            weights=[q for q in prior_visits if q['current_weight_kg'] is not None]
            last_weight=weights[-1] if weights else None
            snap['weight_change_since_prior_kg']=round(weight-last_weight['current_weight_kg'],3) if last_weight and v['current_weight_kg'] is not None else None
            snap['weight_gain_rate_kg_per_week']=round(snap['weight_change_since_prior_kg']/((day-last_weight['gestational_age_days'])/7),4) if snap['weight_change_since_prior_kg'] is not None else None
            usvals=sorted([o for o in obs if o['observation_code']=='estimated_fetal_weight_percentile' and dt(o['available_at'])<=cutoff and o['value_numeric'] is not None],key=lambda o:o['measured_at'])
            snap['efw_percentile_change']=round(usvals[-1]['value_numeric']-usvals[-2]['value_numeric'],3) if len(usvals)>=2 else None
            snap['prenatal_visits_to_date']=visit_count;snap['days_since_previous_visit']=day-prev['gestational_age_days'] if prev else None
            gl=[o for code,o in latest.items() if o and 'mg/dL'==LAB_UNITS[code] and ('glucose' in code or 'ogtt' in code)]
            last_gl=max(gl,key=lambda o:(o['measured_at'],o['observation_id'])) if gl else None
            snap['latest_glucose_value_mg_dl']=last_gl['value_numeric'] if last_gl else None
            snap['glucose_test_type']=(last_gl['observation_code']+':'+last_gl['ogtt_protocol']) if last_gl else None
            for short,code in [('glucose',None),('platelet_count','platelet_count'),('creatinine','serum_creatinine'),('urine_protein','urine_protein_creatinine_ratio'),('ultrasound','estimated_fetal_weight_g')]:
                o=last_gl if short=='glucose' else latest[code]
                snap['days_since_latest_'+short]=round((cutoff-dt(o['measured_at'])).total_seconds()/86400,3) if o else None
            tables['feature_snapshot'].append(snap)
            prior_visits.append(v)
            if day<cfg['prediction_start_ga_days']:continue
            labels={'visit_id':vid}
            view={'patient_id':pid,'pregnancy_id':pg,'visit_id':vid,'gestational_age_weeks':v['gestational_age_weeks'],'feature_snapshot_id':snap['feature_snapshot_id'],'prediction_source':'synthetic_mock'}
            serving={}
            for o in OUTCOMES:
                known=v.get(o+'_known',0)
                reason='pregestational_diabetes' if o=='gdm' and p['pregestational_diabetes'] else 'already_diagnosed' if known else 'none'
                mask=int(reason=='none')
                labels.update({'target_'+o:int(event_times[o] is not None and event_times[o]>cutoff) if mask else None,'mask_'+o:mask,'mask_reason_'+o:reason})
                pred={'prediction_id':f'PRED_{vid}_{o}','prediction_run_id':f'RUN_{vid}', 'visit_id':vid,'pregnancy_id':pg,
                      'feature_snapshot_id':snap['feature_snapshot_id'],'model_version':cfg['model_version'],
                      'preprocessing_version':'MOCK_none_v1','calibration_version':'MOCK_uncalibrated',
                      'threshold_config_version':cfg['threshold_config_version'],'outcome_name':o,
                      'predicted_probability':None,'risk_category':None,
                      'prediction_status':'scored' if mask else 'not_applicable' if reason=='pregestational_diabetes' else 'already_diagnosed',
                      'prediction_timestamp':iso(cutoff+timedelta(seconds=2)),'feature_cutoff_at':iso(cutoff),
                      'gestational_age_days':day,'status_reason':None if mask else reason,
                      'prediction_source':'synthetic_mock','is_synthetic':True,
                      'explanation_source':cfg['explanation_version'],'base_value_logit':None,'other_features_contribution_logit':None,
                      'model_input_features_json':None}
                drivers=[]
                if mask:
                    prob,base,contrib=score_features(snap,o)
                    ranked=sorted(contrib.items(),key=lambda kv:(-abs(kv[1]),kv[0]))
                    top=ranked[:5];residual=sum(c for _,c in ranked[5:])
                    pred.update(predicted_probability=round(prob,10),risk_category=category(prob,cfg['risk_thresholds'][o]),base_value_logit=round(base,10),other_features_contribution_logit=round(residual,10),model_input_features_json=json.dumps(list(contrib)))
                    for rank,(feature,contribution) in enumerate(top,1):
                        entry={'prediction_id':pred['prediction_id'],'feature_snapshot_id':snap['feature_snapshot_id'],'outcome_name':o,
                               'rank':rank,'feature_name':feature,'feature_value':snap.get(feature),
                               'shap_value':round(contribution,10),'shap_scale':'log_odds',
                               'direction':'increases' if contribution>0 else 'decreases' if contribution<0 else 'neutral',
                               'used_mock_imputation':snap.get(feature) is None,'explanation_source':cfg['explanation_version'],'is_synthetic':True}
                        shap.append(entry);drivers.append(entry)
                tables['predictions'].append(pred)
                serving[o]={**pred,'top_5_shap':drivers}
                view.update({o+'_probability':pred['predicted_probability'],o+'_risk':pred['risk_category'],o+'_status':pred['prediction_status']})
            tables['training_labels'].append(labels)
            scored=[pr for pr in serving.values() if pr['prediction_status']=='scored']
            top_pred=max(scored,key=lambda pr:pr['predicted_probability']) if scored else None
            view['highest_unmasked_risk_outcome']=top_pred['outcome_name'] if top_pred else None
            wide.append(view)
            # Deliberately exclude scenario group, birth outcomes and future labels from agent inputs.
            allowed=[f for f in snap if f not in ['patient_id','pregnancy_id','pregnancy_start_date','baseline_recorded_at','race','ethnicity','insurance_type','visit_id','visit_started_at','feature_cutoff_at','feature_snapshot_id','feature_schema_version']]
            payloads.append({'patient_id':pid,'pregnancy_id':pg,'visit_id':vid,'is_synthetic':True,
              'feature_snapshot_id':snap['feature_snapshot_id'],'feature_cutoff_at':iso(cutoff),'model_version':cfg['model_version'],
              'feature_values':{f:snap[f] for f in allowed},'predictions':serving,
              'nutrition_lookup_outcome':top_pred['outcome_name'] if top_pred else None,
              'nutrition_routing_policy':'DEMO: highest unmasked numerical probability; predicted risk is not a diagnosis; no nutrition guidance supplied.',
              'explanation_constraint':'Contributions are fabricated fixtures on log-odds scale. Describe associations; reconcile using baseline, top five and residual.'})
    # Persist canonical tables and full wide snapshots; every dictionary field remains represented.
    columns={k:list(v) for k,v in schema.items() if k!='observation codes'}
    columns['feature_snapshot']=list(dict.fromkeys(schema['pregnancies']+schema['prenatal_visits']+schema['observation codes']+schema['feature_snapshot']))
    columns['predictions']+=['prediction_source','is_synthetic','explanation_source','base_value_logit','other_features_contribution_logit','model_input_features_json']
    for name,records in tables.items():dump_csv(output/(name+'.csv'),records,columns[name])
    dump_csv(output/'shap_top5.csv',shap,list(shap[0]))
    dump_csv(output/'scenario_catalog.csv',scenarios,list(scenarios[0]))
    dump_csv(output/'visit_risk_summary.csv',wide,list(wide[0]))
    dump_csv(output/'snapshot_observation_sources.csv',snapshot_sources,list(snapshot_sources[0]))
    with (output/'agent_inputs.jsonl').open('w') as f:
        for p in payloads:f.write(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n')
    (output/'dictionary.json').write_text(json.dumps(dictionary,indent=2,ensure_ascii=False))
    (output/'schema.json').write_text(json.dumps(columns,indent=2))
    (output/'config_used.json').write_text(json.dumps(cfg,indent=2))
    result=validate(tables,shap,payloads,scenarios,snapshot_sources,schema,cfg,coverage)
    (output/'validation_report.json').write_text(json.dumps(result,indent=2))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir()) if p.is_file() and p.name!='manifest.json'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(result,indent=2))
    return result

def validate(tables,shap,payloads,scenarios,sources,schema,cfg,coverage):
    pgs={p['pregnancy_id']:p for p in tables['pregnancies']}; visits={v['visit_id']:v for v in tables['prenatal_visits']}
    snaps={s['feature_snapshot_id']:s for s in tables['feature_snapshot']}; events={e['pregnancy_id']:e for e in tables['outcome_events']}
    preds={p['prediction_id']:p for p in tables['predictions']};obs={o['observation_id']:o for o in tables['observations']}
    tests={}
    def check(name,condition):
        assert condition, name
        tests[name]='passed'
    check('unique_primary_keys',len(pgs)==len(tables['pregnancies']) and len(visits)==len(tables['prenatal_visits']) and len(preds)==len(tables['predictions']) and len(obs)==len(tables['observations']))
    check('foreign_keys',all(v['pregnancy_id'] in pgs for v in visits.values()) and all(p['visit_id'] in visits and p['feature_snapshot_id'] in snaps for p in preds.values()))
    check('no_post_delivery_visits',all(dt(v['feature_cutoff_at'])<dt(events[v['pregnancy_id']]['delivery_at']) for v in visits.values()))
    check('late_pregnancy_scoring_only',all(p['gestational_age_days']>=cfg['prediction_start_ga_days'] for p in preds.values()))
    check('four_heads_each_scoring_visit',all(len(p['predictions'])==4 for p in payloads) and len(preds)==4*len(payloads))
    check('lab_and_ultrasound_timestamps',all(dt(o['ordered_at'])<=dt(o['measured_at'])<=dt(o['available_at']) for o in obs.values()))
    check('baseline_timing',all(dt(pgs[v['pregnancy_id']]['baseline_recorded_at'])<=dt(v['feature_cutoff_at']) for v in visits.values()))
    check('asof_observation_joins',all(s['observation_id'] is None or dt(s['available_at'])<=dt(snaps[s['feature_snapshot_id']]['feature_cutoff_at']) for s in sources))
    check('bp_pair_consistency',all(v['systolic_bp_mm_hg']>v['diastolic_bp_mm_hg'] for v in visits.values()))
    check('bmi_and_weight_gain_consistency',all(abs(p['prepregnancy_bmi']-p['prepregnancy_weight_kg']/(p['height_cm']/100)**2)<0.011 for p in pgs.values()) and all(v['current_weight_kg'] is None or abs(v['gestational_weight_gain_kg']-(v['current_weight_kg']-pgs[v['pregnancy_id']]['prepregnancy_weight_kg']))<0.002 for v in visits.values()))
    check('nullable_masked_outputs',all((p['prediction_status']=='scored' and 0<=p['predicted_probability']<=1) or (p['prediction_status']!='scored' and p['predicted_probability'] is None and p['risk_category'] is None) for p in preds.values()))
    check('serving_predictions_depend_only_on_snapshot',all(abs(score_features(snaps[p['feature_snapshot_id']],p['outcome_name'])[0]-p['predicted_probability'])<1e-8 for p in preds.values() if p['prediction_status']=='scored'))
    check('delivery_endpoints_match_fixture_rules',all(e['emergency_cesarean_occurred']==int(e['cesarean_urgency_category'] in cfg['emergency_cs_categories']) and e['lga_macrosomia_occurred']==int(e['birthweight_g']>=cfg['macrosomia_weight_g_cutoff'] or e['birthweight_percentile']>cfg['lga_percentile_cutoff']) for e in events.values()))
    check('risk_categories_match_config',all(p['risk_category']==category(p['predicted_probability'],cfg['risk_thresholds'][p['outcome_name']]) for p in preds.values() if p['prediction_status']=='scored'))
    grouped=defaultdict(list)
    for d in shap:grouped[d['prediction_id']].append(d)
    check('exactly_top_five_per_scored_output',all(len(grouped[p['prediction_id']])==5 if p['prediction_status']=='scored' else len(grouped[p['prediction_id']])==0 for p in preds.values()))
    check('top_five_ranked_absolute',all([abs(d['shap_value']) for d in ds]==sorted([abs(d['shap_value']) for d in ds],reverse=True) for ds in grouped.values()))
    check('driver_values_match_snapshot',all(d['feature_name'] in snaps[d['feature_snapshot_id']] and d['feature_value']==snaps[d['feature_snapshot_id']][d['feature_name']] for d in shap))
    check('probability_reconciliation',all(abs(1/(1+math.exp(-(p['base_value_logit']+sum(d['shap_value'] for d in grouped[p['prediction_id']])+p['other_features_contribution_logit'])))-p['predicted_probability'])<1e-8 for p in preds.values() if p['prediction_status']=='scored'))
    check('label_mask_consistency',all((r['mask_'+o]==1 and r['target_'+o] in [0,1]) or (r['mask_'+o]==0 and r['target_'+o] is None) for r in tables['training_labels'] for o in OUTCOMES))
    check('labels_match_event_time',all(r['mask_'+o]==0 or r['target_'+o]==int(events[visits[r['visit_id']]['pregnancy_id']][o+'_event_at'] is not None and dt(events[visits[r['visit_id']]['pregnancy_id']][o+'_event_at'])>dt(visits[r['visit_id']]['feature_cutoff_at'])) for r in tables['training_labels'] for o in OUTCOMES))
    check('gdm_mask_after_diagnosis_or_pregestational_diabetes',all((p['prediction_status']!='scored') == bool(visits[p['visit_id']]['gdm_known'] or pgs[p['pregnancy_id']]['pregestational_diabetes']) for p in preds.values() if p['outcome_name']=='gdm'))
    check('preeclampsia_mask_after_diagnosis',all((p['prediction_status']!='scored') == bool(visits[p['visit_id']]['preeclampsia_known']) for p in preds.values() if p['outcome_name']=='preeclampsia'))
    check('agent_payload_excludes_labels_and_scenarios',all(not any(k.startswith(('target_','mask_','birthweight','delivery_')) or k in ['demo_scenario','no_target_complications'] for k in p['feature_values']) for p in payloads))
    check('all_dictionary_fields_covered',all(all(field in (tables[entity][0] if entity!='observation codes' else snaps[next(iter(snaps))]) for field in fields) for entity,fields in schema.items()))
    check('every_measurement_code_has_available_examples',all(coverage[code]>0 for code in schema['observation codes']))
    check('missing_measurements_present',any(o['missing_reason'] is not None for o in obs.values()) and any(s['missing_reason']=='not_ordered' for s in sources))
    check('no_complications_group_present',sum(s['no_target_complications'] for s in scenarios)>0)
    check('all_three_risk_categories_present',set(p['risk_category'] for p in preds.values() if p['prediction_status']=='scored')=={'Low','Medium','High'})
    check('all_age_bands_present',len(set(s['age_band_years'] for s in scenarios))==len(cfg['age_bands_years']))
    check('all_three_risk_categories_per_head',all(set(p['risk_category'] for p in preds.values() if p['prediction_status']=='scored' and p['outcome_name']==o)=={'Low','Medium','High'} for o in OUTCOMES))
    check('all_probabilities_and_explanations_marked_mock',all(p['prediction_source']=='synthetic_mock' and p['model_version'].startswith('MOCK_') for p in preds.values()) and all(d['is_synthetic'] and d['explanation_source'].startswith('MOCK_') for d in shap))
    return {'status':'passed','checks':tests,'counts':{**{k:len(v) for k,v in tables.items()},'shap_top5':len(shap),'agent_inputs':len(payloads)},
            'scenario_counts':dict(Counter(s['demo_scenario'] for s in scenarios)),
            'age_band_counts':dict(Counter(s['age_band_years'] for s in scenarios)),
            'age_min':min(p['maternal_age_years'] for p in pgs.values()),
            'age_max':max(p['maternal_age_years'] for p in pgs.values()),
            'risk_category_counts':dict(Counter(p['risk_category'] for p in preds.values() if p['prediction_status']=='scored')),
            'risk_category_counts_by_head':{o:dict(Counter(p['risk_category'] for p in preds.values() if p['prediction_status']=='scored' and p['outcome_name']==o)) for o in OUTCOMES},
            'prediction_status_counts':dict(Counter(p['prediction_status'] for p in preds.values())),
            'no_target_complication_pregnancies':sum(s['no_target_complications'] for s in scenarios),
            'eligible_positive_labels_by_head':{o:sum(r['target_'+o]==1 for r in tables['training_labels'] if r['mask_'+o]) for o in OUTCOMES},
            'dictionary_field_count':sum(len(x) for x in schema.values()),
            'source':'synthetic_mock','clinical_validation':False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('data'))
    args=parser.parse_args()
    generate(Path(__file__).parent,args.config,args.output)

if __name__=='__main__':main()
