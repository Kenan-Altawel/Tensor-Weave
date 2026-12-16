# الخطوة 08: `no_grad` و`create_graph`

**الحالة: مكتملة.**

## الهدف

التحكم بتسجيل الرسم الحسابي وإتاحة المشتقات العليا.

## ما أنجزناه

أضفنا مدير السياق `no_grad()` لتعطيل تتبع التدرج بداخل نطاقه، ومدير
`enable_grad()` لتفعيله، مع استعادة الحالة السابقة عند التداخل وبعد الأخطاء.
تعمل الأدوات كمديري سياق وكdecorators. أضفنا اسمًا بديلًا `backprop_enable`
وتصدير واجهات وضع التدرج من حزم المشروع.

أكدنا أن `create_graph=True` يبني غراف اشتقاق جديد ويحتفظ بالرسم الكافي لحساب
المشتقات المتتابعة، وأن `.grad` يبقى `Tensor` قابلًا للاشتقاق.

## الملفات والاختبارات

- [`grad_mode.py`](../../KenanMiniNN/autograd/grad_mode.py)
- [`engine.py`](../../KenanMiniNN/autograd/engine.py)
- [`test_no_grad.py`](../../tests/autograd/test_no_grad.py)
- [`test_higher_order.py`](../../tests/autograd/test_higher_order.py)

اختبارات هذه الخطوة تشمل تعطيل/تفعيل التتبع، القيم المتداخلة، استعادة الحالة
بعد Exception، decorators، والمشتقة الثالثة لدالة مكعبية.
