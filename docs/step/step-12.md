# الخطوة 12: توابع الخسارة

**الحالة: مكتملة.**

## الهدف

قياس الخطأ على تنبؤات النموذج وإعطاء قيمة اشتقاقية قابلة للـ backward
والتحديث.

## ما أنجزناه

أضفنا `MSELoss` لدعم reduction: mean وsum وnone. أضفنا `CrossEntropyLoss`
لـ logits ثنائية الأبعاد وصيغ labels صحيحة، باستخدام log-sum-exp مستقرة
بدون softmax منفصلة. تدعم CrossEntropy نفس reduction الثلاثة وتتحقق من شكل
labels ونوعها.

مشتق CrossEntropy هو `(softmax(logits) - one_hot(labels)) / N` في وضع mean،
بمقياس مناسب لوضع sum أو none.

## الملفات والاختبارات

- [`loss.py` للعمليات](../../KenanMiniNN/ops/loss.py)
- [`loss.py للوحدات](../../KenanMiniNN/nn/modules/loss.py)
- [`test_losses.py`](../../tests/nn/test_losses.py)

اختبارات هذه الخطوة تغطي القيم، backward، mean/sum/none، logits بقيم 1000،
وقيم المثال اليدوي ذات الشكل 2×3.

آخر تشغيل كامل موثق للمجموعة بعد هذه الخطوة: **112 اختباراً ناجحاً**.
