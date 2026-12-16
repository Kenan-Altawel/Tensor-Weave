# الخطوة 03: كائن `Tensor`

**الحالة: مكتملة.**

## الهدف

تغليف مصفوفة NumPy مع البيانات الوصفية اللازمة للتدرج، دون وضع العمليات
الحسابية داخل `Tensor`.

## ما أنجزناه

نفذنا `Tensor.data` وسياسة الأنواع الافتراضية والصريحة ومعلومات
`requires_grad` و`grad` و`creator`/`grad_fn` و`is_leaf`. أضفنا خصائص الشكل
والتحويل والنسخ والمصانع الأساسية، مع منع تفعيل التدرج على البيانات غير
العائمة. بقي `Tensor` حاوياً للبيانات والبيانات الوصفية، وليس مكاناً لتنفيذ
`forward`.

## الملفات والاختبارات

- التنفيذ: [`tensor.py`](../../KenanMiniNN/autograd/tensor.py)،
  [`factory.py`](../../KenanMiniNN/factory.py)،
  [`_dtype.py`](../../KenanMiniNN/_dtype.py)،
  [`_random.py`](../../KenanMiniNN/_random.py)
- الاختبارات: [`test_tensor.py`](../../tests/autograd/test_tensor.py)
- تحققنا من مجموعة الخطوة: **30 اختباراً ناجحاً**.
