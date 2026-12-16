# الخطوة 07: باقي العمليات الرياضية والتحقق العددي

**الحالة: مكتملة.**

## الهدف

توفير العمليات الرياضية والتخفيضات وتحويلات الشكل اللازمة للطبقات،
إضافة إلى اختبار التدرجات بالفرق المحدود.

## ما أنجزناه

أضفنا العمليات العنصرية `exp` و`log` و`sin` و`cos` و`sqrt` و`abs` و`clip`.
أضفنا التخفيضات `sum` و`mean` و`var` و`max` مع دعم المحاور و`keepdims`.
أضفنا reshape وtranspose/permute وgetitem وconcat وstack وbroadcast_to و
squeeze وunsqueeze. أضفنا `gradcheck` للمقارنة بين الاشتقاق التحليلي والفرق
المركزي العددي، مع إسقاط عشوائي لمخرجات المتجهات.

تعامل `max` مع القيم المتساوية باختيار أول حالة كحد أقصى. تم تفعيل اختبارات
مخطط الخطوة 02 للتحقق من القيم الأمامية والخلفية.

## الملفات والاختبارات

- [`elementwise.py`](../../KenanMiniNN/ops/elementwise.py)
- [`reduction.py`](../../KenanMiniNN/ops/reduction.py)
- [`shape.py`](../../KenanMiniNN/ops/shape.py)
- [`linalg.py`](../../KenanMiniNN/ops/linalg.py)
- [`gradcheck.py`](../../KenanMiniNN/autograd/gradcheck.py)
- [`test_activation.py`](../../tests/ops/test_activation.py)
- [`test_reduction.py`](../../tests/ops/test_reduction.py)
- [`test_shape.py`](../../tests/ops/test_shape.py)
- [`test_gradcheck.py`](../../tests/autograd/test_gradcheck.py)
- [`test_assignment_figure.py`](../../tests/spec/test_assignment_figure.py)

آخر تشغيل كامل موثق للمجموعة بعد هذه الخطوة: **79 اختباراً ناجحاً**.
