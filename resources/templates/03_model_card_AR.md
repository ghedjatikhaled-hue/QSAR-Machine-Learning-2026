# بطاقة النموذج — نموذج فارغ

| الحقل | المحتوى المطلوب |
|---|---|
| التعريف | [model_id، version، dataset_card_id، date] |
| السؤال | [endpoint، unit/classes، intended_use، prohibited_use] |
| النموذج | [algorithm، parameters، feature_schema، code، environment، seed] |
| الاختيار | [candidate grid، folds، metric، tie-break، selection lock] |
| المعالجة | [fit-only steps، transformations، training identifiers] |
| الاختبار | [internal/external، n، groups، prevalence، prior access] |
| النتائج | [baseline، CV، holdout، uncertainty، undefined reasons] |
| عتبة التصنيف | [value، provenance، selection rule] |
| مجال التطبيق | [representation، training-only rule، threshold، coverage، inside/outside] |
| المعايرة | [Brier، reliability، calibration status] |
| التفسير | [method، data subset، metric، limitations] |
| التحقق المتين | [Y-randomization، bootstrap، reproducibility، external status] |
| القيود | [negative results، transfer limits، no clinical claims] |
| إتاحة النموذج | [license، security، serialization format، SHA-256، authorized access] |

لا تُحمّل نموذجًا مجهول المصدر. لا تعدل العتبة من الاختبار المعروف ثم تستعمل نتائج التقييم نفسها بوصفها تأكيدية.
