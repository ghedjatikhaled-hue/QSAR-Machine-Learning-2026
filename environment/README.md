# بيئة التشغيل

اختُبرت الأمثلة في Linux، Python 3.13.5 والحزم في [requirements-tested.txt](requirements-tested.txt). هذا قفل مباشر للحزم المستخدمة وليس قفلًا عابرًا للمنصات. البيئة البحثية التاريخية Python 3.12.16 موجودة في [requirements-reference-04A.txt](requirements-reference-04A.txt)، وقد تختلف إتاحة الحزم؛ لا تدّع المطابقة ما لم تقارن الإصدارات.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-tested.txt
python -m pip check
```

لا تتضمن الحزمة ملفات تثبيت المكتبات أو الخطوط؛ اقرأ تراخيصها من مصادرها عند التثبيت. لم يُختبر Windows أو تثبيت جديد في هذه الدفعة.

## البيئة المرجعية لإعادة الإنتاج التاريخية

أعاد R3 إنشاء بيئة Python 3.12.16 مستقلة ومطابقة للإصدارات الـ24 في القفل، ونجح `pip check` قبل التنفيذ وبعده. استخدم قفل المرجع (لا قفل التعليم) للتجارب التاريخية:

```bash
python3.12 -m venv .venv-reference
source .venv-reference/bin/activate
python -m pip install -r environment/requirements-reference-04A.txt
python -m pip check
python --version
```

تحقق من إصدار Python الكامل (3.12.16)، لا الرقم الفرعي 3.12 فقط. RDKit 2026.09.3 ضروري لتمثيل المرجع؛ أعاد R3 تشخيص الاختلاف مع 2025.09.4 في اختبار معزول. لا تعدّل قفل الإصدارات أو مفاتيح البنى أو التقسيمات لإجبار التطابق. إتاحة عجلات التثبيت تعتمد على المنصة والمصدر. R3 استعمل عجلات 04A الموثقة والمحفوظة بشكل خاص ولم يوزعها هنا. البيئة المحلية المختلفة صالحة لبعض الفحوص الوصفية فقط، لا لادعاء إعادة التدريب التاريخي.
