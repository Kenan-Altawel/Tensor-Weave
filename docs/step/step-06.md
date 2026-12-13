# الخطوة 06: العمليات الحسابية وBroadcasting

**الحالة: مكتملة.**

## الهدف

تمكين تعبيرات Tensor المألوفة مثل `a + b` و`a ** 2`، ومعالجة Broadcasting
بحيث يبقى تدرج كل مدخل مطابقاً لشكل مدخلاته الأصلي.

## ما أنجزناه

أضفنا معاملات الجمع والطرح والضرب والقسمة والأس والسالب وضرب المصفوفات،
مع المعاملات العكسية للأعداد والمصفوفات NumPy. أضفنا تحويل القيم الأوتوماتيكي
إلى Tensor وأداة إلغاء Broadcasting بجمع محاور التدرج الزائدة وإعادته إلى
الشكل الأصلي.

## الدوال والملفات

- تنفيذ العمليات: [`arithmetic.py`](../../KenanMiniNN/ops/arithmetic.py)
- تحويل القيم وإلغاء Broadcasting:
  [`_utils.py`](../../KenanMiniNN/ops/_utils.py)
- معاملات Tensor:
  [`tensor.py`](../../KenanMiniNN/autograd/tensor.py)
- تصدير عمليات الحزمة:
  [`ops/__init__.py`](../../KenanMiniNN/ops/__init__.py)

## الاختبارات والتحقق

- [`test_arithmetic.py`](../../tests/ops/test_arithmetic.py)
- [`test_broadcast.py`](../../tests/ops/test_broadcast.py)

تمت التغطية للعمليات المطلوبة، والمعاملات العكسية، والأس، وضرب المصفوفات،
وحالات `(3,1)+(1,4)` و`scalar+matrix` و`vector*matrix`.
اختبار المجموعة الشامل الأخير نجح بـ **70 اختباراً**.
