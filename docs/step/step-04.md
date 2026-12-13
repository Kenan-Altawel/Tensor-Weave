# الخطوة 04: `Function` وعمليتا `Add` و`Mul`

**الحالة: مكتملة.**

## الهدف

إنشاء العلاقة بين المدخلات والمخرجات التي تسمح بتسجيل رسم الحساب وحساب
المشتقات لاحقاً.

## ما أنجزناه

أضفنا أساس `Function`: ينفذ `forward` على مصفوفات NumPy ويعيد `backward`
تدرجات على هيئة `Tensor`. تحتفظ الدالة بمدخلاتها، بينما تشير إلى المخرجات
بمراجع ضعيفة؛ والمخرجات المتتبعة تحتفظ بمبدعها. اعتمدنا تدرجات `Tensor`
لإبقاء دعم `create_graph=True` والمشتقات العليا، وأضفنا وضع التدرج وعمليتي
الجمع والضرب.

## الملفات والاختبارات

- التنفيذ: [`function.py`](../../KenanMiniNN/autograd/function.py)،
  [`grad_mode.py`](../../KenanMiniNN/autograd/grad_mode.py)،
  [`arithmetic.py`](../../KenanMiniNN/ops/arithmetic.py)
- الاختبارات: [`test_function.py`](../../tests/autograd/test_function.py)،
  [`test_arithmetic.py`](../../tests/ops/test_arithmetic.py)
- اختبرنا metadata والملكية وweakref وعمليات الجمع والضرب؛ نجحت مجموعة
  الاختبارات آنذاك.
