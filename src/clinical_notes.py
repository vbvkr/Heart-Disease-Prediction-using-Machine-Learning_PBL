"""
Clinical interpretation of the SHAP findings.

Each entry connects an empirical SHAP pattern to the established cardiovascular
risk-factor literature.  The point of writing these down in code rather than in
prose in one notebook cell is that the notebook renders paragraphs only for the
features that actually land in the top-5 of *this* run -- so the interpretation
cannot drift out of sync with the model.

References are given by cohort / consortium name.  They are the standard sources
for each association and are deliberately cited at that level of granularity:
this is an observational BRFSS analysis, and pinning a cross-sectional
self-report association to a specific effect estimate from a prospective cohort
would overstate what these data can support.
"""

from __future__ import annotations

CLINICAL_NOTES: dict[str, str] = {
    "AgeCategory": (
        "**Age category — the dominant predictor.** SHAP values rise monotonically "
        "across the thirteen age bands, and the transition from a risk-reducing to a "
        "risk-increasing contribution occurs around the 55-64 band. This is the single "
        "most established finding in cardiovascular epidemiology: age is the strongest "
        "non-modifiable risk factor, and every major clinical risk equation — the "
        "Framingham Risk Score, the ACC/AHA Pooled Cohort Equations, and the European "
        "SCORE2 model — carries age as its highest-weighted term, with coronary event "
        "incidence rising steeply after roughly 45 in men and 55 in women. The model "
        "recovering this ordering unsupervised, from an ordinal encoding it was never "
        "told was ordered, is a useful sanity check on the pipeline. It also carries a "
        "warning: a model whose leading term is age will inevitably be least sensitive "
        "in younger patients, which is exactly what the age-stratified fairness audit "
        "below shows."
    ),
    "GenHealth": (
        "**Self-rated general health — the strongest modifiable-adjacent signal.** "
        "Poorer self-rated health pushes predicted risk up sharply, and the effect is "
        "far from linear: the gap between *Poor* and *Fair* is much larger than the gap "
        "between *Very good* and *Excellent*. Single-item self-rated health is one of "
        "the most reliably replicated predictors in population health research — it "
        "predicts all-cause mortality and cardiovascular events even after adjustment "
        "for objectively measured clinical variables (DeSalvo and colleagues' "
        "meta-analysis of self-rated health and mortality is the standard reference). "
        "The mechanism is presumably that a single subjective rating aggregates "
        "symptom burden, undiagnosed disease and functional status that the other "
        "survey items capture only piecemeal. Its prominence here is therefore "
        "credible, but it is also the feature most exposed to reverse causation: "
        "people who already know they have heart disease rate their health worse "
        "*because* of it."
    ),
    "Sex": (
        "**Sex.** Male respondents receive a consistent positive SHAP contribution. "
        "This matches the well-documented sex gap in coronary heart disease onset — the "
        "INTERHEART study placed first myocardial infarction roughly a decade earlier "
        "in men than in women, with women's risk converging after menopause. The "
        "clinically important caveat is that this dataset records a diagnosis, not an "
        "event, and women are under-diagnosed for coronary disease relative to their "
        "true event rate: symptom presentation differs, and referral for definitive "
        "testing is documented to be less frequent. A model trained on diagnosis labels "
        "will therefore learn some part of the diagnostic gap alongside the biological "
        "one, and will propagate it."
    ),
    "Stroke": (
        "**Stroke history.** Prior stroke produces one of the largest single-feature "
        "jumps in predicted risk. Physiologically this is expected rather than "
        "surprising: ischaemic stroke and coronary heart disease share an "
        "atherosclerotic substrate and essentially the same risk-factor profile, so "
        "cerebrovascular disease is a marker of systemic vascular disease. In risk-"
        "equation terms, established cerebrovascular disease is normally treated as a "
        "secondary-prevention indication rather than as one input among many."
    ),
    "Diabetic": (
        "**Diabetes status.** The ordinal encoding behaves as intended: the *Yes* level "
        "raises risk substantially, the borderline level much less, and gestational "
        "diabetes sits close to the no-diabetes level. The Emerging Risk Factors "
        "Collaboration's pooled analysis put diabetes at roughly a doubling of coronary "
        "heart disease risk independent of conventional risk factors, and diabetes is "
        "an explicit term in both the Pooled Cohort Equations and SCORE2-Diabetes. The "
        "small effect the model assigns to the gestational level is consistent with the "
        "literature that gestational diabetes elevates *later-life* risk without "
        "conferring the same concurrent risk as type 2 diabetes."
    ),
    "Smoking": (
        "**Smoking.** A positive and fairly uniform contribution across respondents. "
        "INTERHEART identified current smoking as one of the largest population-"
        "attributable risks for first myocardial infarction worldwide, with a clear "
        "dose-response. The dependence plot here is flatter than that literature would "
        "predict, and the likely reason is measurement: BRFSS asks a single lifetime "
        "threshold question (100+ cigarettes ever) rather than pack-years or current "
        "status, so intensity, duration and cessation are all collapsed into one bit. "
        "This is a good example of the model's ceiling being set by instrument design "
        "rather than by algorithm choice."
    ),
    "DiffWalking": (
        "**Difficulty walking or climbing stairs.** Functional limitation raises "
        "predicted risk markedly. This is best read as a marker rather than a cause: "
        "reduced exercise tolerance is a presenting feature of heart failure, angina "
        "and peripheral arterial disease, and gait-speed / functional-capacity measures "
        "are established predictors of cardiovascular outcomes in older adults. Because "
        "it can be a *consequence* of prevalent heart disease, it is one of the features "
        "most likely to be inflating apparent performance in this cross-sectional design."
    ),
    "KidneyDisease": (
        "**Kidney disease.** Reported kidney disease contributes a clear positive "
        "shift. Chronic kidney disease is widely treated as a coronary risk equivalent: "
        "the Chronic Kidney Disease Prognosis Consortium showed graded increases in "
        "cardiovascular mortality with declining eGFR and rising albuminuria, and CKD "
        "is a risk-modifier in current prevention guidelines. Shared upstream causes "
        "(hypertension, diabetes) explain much of the association."
    ),
    "PhysicalHealth": (
        "**Days of poor physical health (past 30).** Risk rises with reported unwell "
        "days, steeply at first and then flattening — most of the information is in the "
        "distinction between *none* and *some*, not in the exact count. Like "
        "self-rated health, this is a general morbidity-burden proxy rather than a "
        "cardiac-specific measurement, and it is subject to the same reverse-causation "
        "concern."
    ),
    "BMI": (
        "**Body mass index.** The dependence plot is non-monotone: risk is elevated at "
        "both low and high BMI, with the minimum in the mid-to-upper normal range. The "
        "high-BMI arm is the expected obesity-CVD association; the low-BMI arm most "
        "likely reflects reverse causation and confounding by illness-related weight "
        "loss and smoking, the same phenomenon that produces the much-debated 'obesity "
        "paradox' in cardiovascular cohorts. A linear model cannot represent this shape "
        "at all, which is part of why the gradient-boosted models extract more signal "
        "from BMI than logistic regression does."
    ),
    "SleepTime": (
        "**Sleep duration.** A shallow U-shape: both short (<6h) and long (>9h) "
        "reported sleep carry slightly elevated risk relative to 7-8 hours. This "
        "matches meta-analyses of sleep duration and cardiovascular outcomes, where "
        "long sleep is generally interpreted as a marker of comorbidity rather than a "
        "cause. The effect size the model assigns is small, and given self-reported "
        "sleep is known to be poorly correlated with actigraphy, it should not be "
        "over-interpreted."
    ),
    "PhysicalActivity": (
        "**Physical activity.** Reported activity in the past 30 days lowers predicted "
        "risk. The protective association of regular physical activity with coronary "
        "outcomes is well established across cohorts, though the binary BRFSS item "
        "(any activity vs none) is a blunt instrument next to the volume-and-intensity "
        "measures those studies used."
    ),
    "AlcoholDrinking": (
        "**Heavy alcohol consumption.** The contribution is small and, in this model, "
        "slightly protective on average — a pattern that should be treated as a "
        "artefact of the survey definition rather than a finding. The item flags heavy "
        "drinking only, so lifelong abstainers and former drinkers who quit for health "
        "reasons are pooled into the reference group; this 'sick quitter' effect is the "
        "standard explanation for apparently protective alcohol associations in "
        "cross-sectional data, and Mendelian-randomisation studies do not support a "
        "cardioprotective effect."
    ),
    "Asthma": (
        "**Asthma.** A modest positive contribution, consistent with observational "
        "reports of increased cardiovascular risk in adults with asthma, plausibly "
        "mediated by systemic inflammation and by shared behavioural risk factors."
    ),
    "SkinCancer": (
        "**Skin cancer history.** A small positive contribution with no direct "
        "mechanistic interpretation. It is most plausibly a proxy for age and for "
        "healthcare contact — people who see clinicians more often accumulate more "
        "diagnoses of every kind, heart disease included. This is a detection-bias "
        "pathway, and it is a useful reminder that SHAP explains the *model*, not the "
        "biology."
    ),
    "MentalHealth": (
        "**Days of poor mental health (past 30).** A small positive contribution. "
        "Depression and chronic psychological stress are recognised in cardiovascular "
        "prevention guidance as risk-enhancing factors, with both behavioural and "
        "neuroendocrine pathways proposed, but the effect here is modest relative to "
        "the physical-health items."
    ),
}


def note_for(feature: str) -> str:
    """Clinical paragraph for a feature, with a graceful fallback."""
    if feature in CLINICAL_NOTES:
        return CLINICAL_NOTES[feature]
    if feature.startswith("Race_"):
        return (
            f"**{feature}.** Race indicators contribute comparatively little to the "
            "model output relative to age and general health, but their small average "
            "contribution should not be read as evidence that the model treats groups "
            "equally: the subgroup audit below measures error rates directly and finds "
            "disparities that the SHAP magnitudes do not reveal. Race in this dataset "
            "is a social rather than a biological variable, and any association it "
            "carries is best interpreted as a proxy for differential exposure, "
            "healthcare access and diagnostic opportunity."
        )
    return f"**{feature}.** No pre-registered clinical annotation for this feature."
