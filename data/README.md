# مصادر البيانات

المصدران البحثيان المختاران:

- CYP3A4: [PubChem AID1645841](https://pubchem.ncbi.nlm.nih.gov/bioassay/1645841)، NCGC/NCATS/NIH، version 1 revision 1، لقطة 2026-12-02 UTC. النشاط AC50 في اختبار P450-Glo، pAC50=6−log10(AC50 بالميكرومولار).
- hERG: [PubChem AID588834](https://pubchem.ncbi.nlm.nih.gov/bioassay/588834)، NCGC/NIEHS/NTP، version 2 revision 1، لقطة 2026-12-02 UTC. تصنيف نتائج الاختبار الوظيفي ضمن ظروفه، لا إثبات سلامة قلبية.

تراجع [سياسة NCBI](https://www.ncbi.nlm.nih.gov/home/about/policies/) و[مصادر PubChem](https://pubchem.ncbi.nlm.nih.gov/sources). قد تكون بعض المواد من أطراف ثالثة. لا يُعامل PubChem كله على أنه CC0. التنزيل الحالي لا يضمن الحصول على اللقطة التاريخية نفسها.

توجد نسخ المدخلات المشتقة للاستخدام الخاص في ملحق منفصل؛ لا تعيد تنزيل بيانات جديدة ثم تسميها اللقطة المقفلة. لا تُوزع ملفات البيانات الخام أو النماذج المتسلسلة هنا.

## استرجاع البيانات من مصدرها

أضيف [بيان اللقطة](source_snapshot_manifest.json) لـ54 دفعة CSV الأصلية من الاختبارين المختارين (روابط PubChem وبصمات الملفات وأحجامها فقط). من جذر المستودع:

```bash
python tools/fetch_snapshot.py --download --out runs/source_02A
```

أو للتحقق من ملفات سبق الحصول عليها:

```bash
python tools/fetch_snapshot.py --verify --out /path/to/source_02A
```

تتوقف الأداة إذا تغيرت استجابة المصدر أو لم تطابق بصمتها. هذه الأداة توفر مسار استرجاع المصدر، ولا تعيد إنشاء المدخلات المشتقة ولا الأقفال أو النماذج تلقائيًا. لا يعوض هذا عن التحقق من الحقوق أو إعادة الإنتاج الكاملة.
