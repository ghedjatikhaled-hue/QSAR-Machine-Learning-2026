# بيئة التشغيل

اختُبرت الأمثلة في Linux، Python 3.13.5 والحزم في [requirements-tested.txt](requirements-tested.txt). هذا قفل مباشر للحزم المستخدمة وليس قفلًا عابرًا للمنصات. البيئة البحثية التاريخية Python 3.12.16 موجودة في [requirements-reference-04A.txt](requirements-reference-04A.txt)، وقد تختلف إتاحة الحزم؛ لا تدّع المطابقة ما لم تقارن الإصدارات.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-tested.txt
python -m pip check
```

لا تتضمن الحزمة ملفات تثبيت المكتبات أو الخطوط؛ اقرأ تراخيصها من مصادرها عند التثبيت. لم يُختبر Windows أو تثبيت جديد في هذه الدفعة.
