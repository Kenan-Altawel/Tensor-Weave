# الخطوة 11: `Linear` وتوابع التفعيل

**الحالة: مكتملة.**

## الهدف

إضافة أول طبقة Linear قابلة للتعلم ودوال التفعيل المطلوبة لبناء شبكات MLP.

## ما أنجزناه

أضفنا `Linear(in_features, out_features, bias=True)` بأوزان من الشكل
(out_features, in_features) وانحياز اختياري، مع تهيئة خطية حسب نطاق
PyTorch. أضفنا `ReLU` و`Sigmoid` و`Tanh` و`Softmax` كعمليات وكوحدات
Module، وأضفنا دوالًا وظيفية مقابلة في `nn.functional`.

استخدمت Softmax طرح الحد الأعظم قبل exponent لتجنب overflow. Sigmoid يستخدم
فرعًا مستقراً للقيم الموجبة والسالبة. ReLU عند الصفر مشتقه صفر.

## الملفات والاختبارات

- [`linear.py`](../../KenanMiniNN/nn/modules/linear.py)
- [`activation.py`](../../KenanMiniNN/nn/modules/activation.py)
- [`ops/activation.py`](../../KenanMiniNN/ops/activation.py)
- [`functional.py`](../../KenanMiniNN/nn/functional.py)
- [`test_linear.py`](../../tests/nn/test_linear.py)
- [`test_activation.py`](../../tests/ops/test_activation.py)

اختبارات هذه الخطوة تغطي الشكل والمعاملات والانحياز، التدرج العددي،
وإخراج Softmax للقيم الكبيرة، وتدرجات المدخل والوزن والانحياز.

آخر تشغيل كامل موثق للمجموعة بعد هذه الخطوة: **107 اختباراً ناجحاً**.
