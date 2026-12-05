# مصادر البيانات

المصدران البحثيان المختاران:

- CYP3A4: [PubChem AID1645841](https://pubchem.ncbi.nlm.nih.gov/bioassay/1645841)، NCGC/NCATS/NIH، version 1 revision 1، لقطة 2026-12-02 UTC. النشاط AC50 في اختبار P450-Glo، pAC50=6−log10(AC50 بالميكرومولار).
- hERG: [PubChem AID588834](https://pubchem.ncbi.nlm.nih.gov/bioassay/588834)، NCGC/NIEHS/NTP، version 2 revision 1، لقطة 2026-12-02 UTC. تصنيف نتائج الاختبار الوظيفي ضمن ظروفه، لا إثبات سلامة قلبية.

تراجع [سياسة NCBI](https://www.ncbi.nlm.nih.gov/home/about/policies/) و[مصادر PubChem](https://pubchem.ncbi.nlm.nih.gov/sources). قد تكون بعض المواد من أطراف ثالثة. لا يُعامل PubChem كله على أنه CC0. التنزيل الحالي لا يضمن الحصول على اللقطة التاريخية نفسها.

توجد نسخ المدخلات المشتقة للاستخدام الخاص في ملحق منفصل؛ لا تعيد تنزيل بيانات جديدة ثم تسميها اللقطة المقفلة. لا تُوزع ملفات البيانات الخام أو النماذج المتسلسلة هنا.

## استرجاع البيانات من مصدرها

أضيف [بيان اللقطة](source_snapshot_manifest.json) لـ54 دفعة CSV الأصلية من الاختبارين المختارين (روابط PubChem وبصمات الملفات وأحجامها فقط). من جذر المستودع:

```bash
python tools/fetch_snapshot.py --download --out runs/source_snapshot
```

أو للتحقق من ملفات سبق الحصول عليها:

```bash
python tools/fetch_snapshot.py --verify --out /path/to/source_02A
```

تتوقف الأداة إذا تغيرت استجابة المصدر أو لم تطابق بصمتها. هذه الأداة توفر مسار استرجاع المصدر، ولا تعيد إنشاء المدخلات المشتقة ولا الأقفال أو النماذج تلقائيًا. لا يعوض هذا عن التحقق من الحقوق أو إعادة الإنتاج الكاملة.

## استرجاع المصدر: استرجاع مرن للملفات الأصلية

تعالج أداة `fetch_snapshot.py` الرد الجزئي تلقائيًا: تستخرج معرفات SID المطلوبة، وتعيد طلب الناقص في مجموعات أصغر، وتقارن ترويسة CSV، وترفض التكرار المتعارض، وترتب السجلات حسب RESULT_TAG قبل مقارنة SHA-256 والحجم. تحفظ الملفات المطابقة فقط، وتستأنف بالملفات الموجودة المطابقة دون استبدالها. لا يتجاوز الطلب المتسلسل سقف PubChem (5 طلبات/ثانية)؛ مهلة 30 ثانية ومحاولات محدودة وتوقف عند تغير اللقطة.

استرجاع كل الدفعات:

```bash
python tools/fetch_snapshot.py --download --out runs/source_snapshot --report runs/source_download_report.json
```

استرجاع دفعة واحدة أو دمج ملفات CSV تم تنزيلها من المتصفح (مثال):

```bash
python tools/fetch_snapshot.py --download --batch raw/AID588834/batch001.csv --out runs/source_snapshot
python tools/fetch_snapshot.py --import-csv data.csv 'data (1).csv' --batch raw/AID588834/batch001.csv --out runs/source_browser
```

التحقق وإعادة اختبار معالجة النقص (محاكاة الاستجابات باستخدام الملفات المحلية فقط):

```bash
python tools/fetch_snapshot.py --verify --out runs/source_snapshot
python tools/test_fetch_snapshot.py --fixture runs/source_snapshot --report runs/recovery_tests.json
```

نجح فحص كل 54 دفعة مؤرشفة ومحاكاة نقص سجلين في كل منها، ونجح دمج الملفين اللذين استرجعهما المؤلف من PubChem في دفعة hERG الأولى. هذا كان اختبارًا حيًا لدفعة واحدة بمساعدة المتصفح. في إعادة الإنتاج الأساسي حُلّ عائق التنزيل عمليًا: 54 استجابة حية في 54 طلبًا، 5,431,920 بايت، مطابقة كاملة للبصمات التاريخية. لا يضمن ذلك توفر المصدر أو عدم تغيره مستقبلًا. لا تعتبر اللقطة الجديدة مطابقة حتى ينجح التحقق لكل ملف. لا ترفع مجلد `runs/` إلى Git.
