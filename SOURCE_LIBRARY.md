# تشغيل المكتبة من البيانات الرسمية

هذا مسار برمجي من المصدر إلى مدخلات المختبرات الـ22. لا يغير تجارب الكتاب أو يسمح بالنشر العام. الشيفرات الأصلية MIT، والرسوم والموارد التعليمية الأصلية متاحة مجانًا مع حفظ حقوق المؤلف وفق الاعتماد؛ بيانات الأطراف الأخرى تُسترجع من مصادرها الرسمية ولا يعاد ترخيصها تلقائيًا.

أنشئ بيئة مستقلة Python3.12.16 وثبت الحزم الـ24 في `environment/requirements-reference-04A.txt`، ثم تحقق من تطابقها و`pip check`. أبقِ المخرجات الفردية تحت `runs/` المستثنى من Git. لا تستخدم `python -O`.

عند البدء دون ذاكرة مصدر موثقة، نفذ خطوات `REPRODUCE.md`: تنزيل الدفعات الـ54، والتحضير المقفول، ثم إعادة إنتاج النماذج الرئيسية. عند توافر مخرجات موثقة لتلك الخطوات، يجوز استعمالها بعد مطابقة بصماتها وأقفالها؛ لا يلزم تكرار224ملاءمة رئيسية سليمة. لا يمكن ضمان ثبات استجابات PubChem مستقبلًا، ولا يجوز استبدال لقطة تغيرت بأخرى وتجاوز فحصها.

```bash
python tools/fetch_snapshot.py --download --out runs/source --report runs/source_download.json
python tools/replay_prepare.py --source runs/source --out runs/prepared
python tools/replay_fit.py --prepared runs/prepared --out runs/main
```

لا تتابع أي خطوة أخفقت بوابتها. نفذ الجسر والتشخيصات وفحص الطيات أولًا، ثم التجارب المتقدمة بالشبكة والطيات والبذور الأصلية:

```bash
python tools/replay_advanced.py prepare --prepared runs/prepared --main runs/main --out runs/advanced
python tools/replay_advanced.py run --out runs/advanced --stage diagnostics
python tools/replay_advanced.py run --out runs/advanced --stage split-check
python tools/replay_advanced.py run --out runs/advanced --stage y
python tools/replay_advanced.py run --out runs/advanced --stage importance
python tools/replay_advanced.py run --out runs/advanced --stage random
python tools/replay_advanced.py run --out runs/advanced --stage figures
```

هذه مراحل منفصلة.4400ملاءمةY كاملة، و10نسخ طيات تفسيرية و51350درجة تبديل، و224ملاءمة عشوائية. تنطبق حدود4GiB و1800ثانية على كل عامل حسابي، وقد يستغرق تسلسل العوامل وقتًا أطول. تحقَّق من نقاط الحفظ وبصماتها؛ لا تعاود مرشحًا غير مكتمل بصمت ولا تعدل الأقفال. يظل Random Split مقارنة تعليمية استكشافية بعد معرفة الاختبار الأصلي، لا اختبارًا تأكيديًا جديدًا.

تحتاج مقارنة المصادر في الفصل الخامس أيضًا دفعتَيJNK3 المرفوضتين. الأداة الجديدة تسترجعهما من PubChem وتقبل البايتات المطابقة فقط. يولد البناء التالي مدخلات المختبرات من المخرجات التي أنشأها القارئ؛ لا يقرأ ملحق المؤلف ولا نماذج مخزنة:

```bash
python tools/fetch_lab_source.py --out runs/additional_source
python tools/build_lab_inputs.py base --prepared runs/prepared --main runs/main --advanced runs/advanced --additional-source runs/additional_source --out runs/lab_inputs
python tools/build_lab_inputs.py finish --advanced runs/advanced --out runs/lab_inputs
python tools/run_labs.py --all --support runs/lab_inputs --out runs/book_labs
```

يسمح وضع الفصل الأول الجديد بالقراءة من أدلة مصدر مولدة ومربوطة ببيانSHA-256، مع إبقاء وضع أرشيف04A القديم وفحص بصمته كما كان. يحرس منفذ المختبرات الملفات والشبكة، ويسجل ملاءمات الأمثلة الاصطناعية الصغيرة منفصلة عن الأبحاث. لا تُعاد ملاءمة النماذج البحثية أثناء تشغيل المختبرات. يرفض `--all` مدخلات لم تُستكمل فيها أدلةY وأهمية الميزات، ويتوقف عند أول إخفاق.

تعرض تقاريرR5 في المشروع الخاص ما نُفذ فعليًا وحالات النجاح والفشل وعدم التنفيذ. هذا المستند يصف الأوامر؛ لا يغني عن إيصالات تنفيذها ولا يزعم تحققًا خارجيًا أو تحكيمًا مستقلًا أو بدء09A. لا تنقل `runs/` أو نقاطالحفظ أو بيانات النشاط أو النماذج المحلية إلى GitHub.

## التحقق من الأدلة المحفوظة دون إعادة ملاءمة

تطبق أداة `tools/pi_acceptance.py` قاعدة المطابقة العددية الموثقة في دليل التجارب المتقدمة. تحفظ المقارنة الدقيقة القديمة منفصلة عن القرار المعتمد. تُقارن جميع الميزات حسب معرفاتها وأسمائها ومتوسطاتها وقيم الطيات الخمس وانحرافاتها، وترفض أي تغير في الفئة العددية المستقرة أو فرق أكبر من 1e-8. لا تُقرب الجداول الأصلية ولا تُستبدل نتائجها. `python tools/test_pi_acceptance.py` يختبر سبع حالات بما فيها رفض القيم غير المنتهية والتكرار وتغير القيم خارج الهامش.

نجح توليد مدخلات جميع المختبرات؛ اختُبر 21 مختبرًا في بيئة المرجع و18 لاحقًا في البيئة المحلية. لا يُعد ذلك تشغيلًا موحدًا باردًا للـ22؛ محاولة `--all` المحلية توقفت عند الفصل الأول بسبب حارس الشبكة أثناء استخدام Matplotlib معدل في بيئة التنفيذ. لا تعطّل الحارس. شغّل المسار في بيئة Linux المرجعية العادية؛ احتفظ بالإيصالات وقارن البصمات. لم يُثبت توليد الأشكال النهائي الجديد.
