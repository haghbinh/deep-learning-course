# فصل ۸: سنجش عملکرد ادامه...
## بخش 2-8
---
## بخش دوم: ارزیابی مدل در رگرسیون و طبقه‌بندی

در بخش اول دیدیم که عملکرد را باید روی دادهٔ آزمون سنجید. اما با چه عددی؟ پاسخ به **نوع مسئله** بستگی دارد:

- در **رگرسیون** (Regression) خروجی یک عدد پیوسته است، مثل دما یا قیمت. پیش‌بینی می‌تواند «کمی» یا «خیلی» اشتباه باشد.
- در **طبقه‌بندی** (Classification) خروجی یکی از چند کلاس است، مثل رقم ۰ تا ۹. پیش‌بینی یا درست است یا غلط.

> [!question] پرسش این بخش
> در هر نوع مسئله، عملکرد مدل را با چه معیاری بسنجیم؟

| موضوع                  | رگرسیون                                  | طبقه‌بندی                                       |
| ---------------------- | ---------------------------------------- | ----------------------------------------------- |
| خروجی مدل              | یک عدد پیوسته                            | یک کلاس (کلاس با بیشترین احتمال)                 |
| زیان رایج در آموزش     | کمترین مربعات                             | آنتروپی متقاطع                                   |
| معیارهای رایج ارزیابی  | معیارهای MSE، RMSE، MAE و ضریب تعیین     | دقت، ماتریس درهم‌ریختگی، Precision، Recall و F1 |

---

### ارزیابی در رگرسیون

فرض کنید $I$ نمونهٔ آزمون با مقدار واقعی $y_i$ و پیش‌بینی $\hat{y}_i$ داریم.

**میانگین مربعات خطا** (Mean Squared Error) همان زیان کمترین مربعات است:

$$
\mathrm{MSE} = \frac{1}{I}\sum_{i=1}^{I} (y_i - \hat{y}_i)^2
$$

**ریشهٔ میانگین مربعات خطا** (Root Mean Squared Error) هم‌واحدِ خروجی است و «اندازهٔ معمول خطا» را نشان می‌دهد:

$$
\mathrm{RMSE} = \sqrt{\mathrm{MSE}}
$$

**میانگین قدرمطلق خطا** (Mean Absolute Error):

$$
\mathrm{MAE} = \frac{1}{I}\sum_{i=1}^{I} |y_i - \hat{y}_i|
$$

در RMSE خطاهای بزرگ به توان ۲ می‌رسند و اثرشان بیشتر می‌شود؛ پس MAE در برابر داده‌های پرت (Outlier) مقاوم‌تر است.

**ضریب تعیین** (Coefficient of determination) مدل را با ساده‌ترین مدل ممکن، یعنی پیش‌بینی همیشگی میانگین $\bar{y}$، مقایسه می‌کند:

$$
R^2 = 1 - \frac{\sum_{i} (y_i - \hat{y}_i)^2}{\sum_{i} (y_i - \bar{y})^2}
$$

مقدار ۱ یعنی پیش‌بینی کامل، مقدار ۰ یعنی مدل بهتر از پیش‌بینی میانگین نیست و مقدار منفی یعنی از آن هم بدتر است.

> [!example] مثال دستی
> مقادیر واقعی $y = [3, 5, 2, 6]$ و پیش‌بینی‌ها $\hat{y} = [2.5, 5, 3, 5]$ هستند؛ پس خطاها $[0.5, 0, -1, 1]$ است:
>
> $$
> \mathrm{MSE} = \frac{0.25 + 0 + 1 + 1}{4} = 0.5625, \qquad \mathrm{RMSE} = 0.75, \qquad \mathrm{MAE} = \frac{0.5 + 0 + 1 + 1}{4} = 0.625
> $$
>
> میانگین مقادیر واقعی ۴ است:
>
> $$
> R^2 = 1 - \frac{2.25}{1 + 1 + 4 + 4} = 0.775
> $$

#### مثال: برازش یک تابع نویزدار

داده‌ها از رابطهٔ $y = \sin(3x)$ به‌علاوهٔ نویز با انحراف معیار $0.2$ ساخته می‌شوند: ۲۰۰ نمونه برای آموزش و ۱۰۰ نمونه برای آزمون.

**گام ۱ — داده‌ها.**

```python
import torch
import torch.nn as nn
torch.manual_seed(0)

def make_data(n):
    x = torch.rand(n, 1) * 4 - 2                    # inputs in [-2, 2]
    y = torch.sin(3 * x) + 0.2 * torch.randn(n, 1)  # true function + noise (std 0.2)
    return x, y

x_train, y_train = make_data(200)
x_test, y_test = make_data(100)
```

نمودار پراکندگی داده‌ها؛ داده‌های آموزش و آزمون با دو رنگ متفاوت:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 3.5))
plt.scatter(x_train, y_train, s=12, color="tab:blue", label="train (200)")
plt.scatter(x_test, y_test, s=12, color="tab:orange", label="test (100)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

![نمودار پراکندگی داده‌های آموزش و آزمون](../img/ch8_regression_data.png)

- نقطه‌های آبی ۲۰۰ نمونهٔ آموزش و نقطه‌های نارنجی ۱۰۰ نمونهٔ آزمون‌اند. هر دو از یک تابع سینوسی ساخته شده‌اند و به دلیل نویز، حدود این منحنی پراکنده‌اند.

**گام ۲ — آموزش.** یک شبکه با دو لایهٔ پنهان ۶۴واحدی را با Adam آموزش می‌دهیم و هر ۵۰۰ گام، MSE آموزش و آزمون را چاپ می‌کنیم:

```python
model = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(1, 2001):
    loss = ((model(x_train) - y_train) ** 2).mean()     # least-squares loss (MSE)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        with torch.no_grad():
            test_mse = ((model(x_test) - y_test) ** 2).mean().item()
        print(f"step {step:4d} | train MSE {loss.item():.4f} | test MSE {test_mse:.4f}")
```

```
step  500 | train MSE 0.0397 | test MSE 0.0420
step 1000 | train MSE 0.0403 | test MSE 0.0459
step 1500 | train MSE 0.0381 | test MSE 0.0407
step 2000 | train MSE 0.0381 | test MSE 0.0419
```

**گام ۳ — معیارها روی دادهٔ آزمون** با توابع آمادهٔ `sklearn.metrics`:

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

with torch.no_grad():
    y_hat = model(x_test)
mse = mean_squared_error(y_test, y_hat)
print(f"MSE = {mse:.4f}  RMSE = {mse ** 0.5:.4f}  "
      f"MAE = {mean_absolute_error(y_test, y_hat):.4f}  R2 = {r2_score(y_test, y_hat):.4f}")
```

```
MSE = 0.0419  RMSE = 0.2046  MAE = 0.1588  R2 = 0.9190
```

خطای معمول پیش‌بینی (RMSE) حدود $0.20$ است؛ یعنی تقریباً به اندازهٔ نویز داده‌ها. مدل بهتر از این نمی‌تواند باشد.

**گام ۴ — مقایسه با مدل پایه.** برای اینکه بفهمیم عدد به‌دست‌آمده خوب است یا نه، آن را با مدلی مقایسه می‌کنیم که همیشه میانگین دادهٔ آموزش را پیش‌بینی می‌کند:

```python
baseline = torch.full_like(y_test, y_train.mean().item()) # always predict the training mean
mse_b = mean_squared_error(y_test, baseline)
print(f"baseline: RMSE = {mse_b ** 0.5:.4f}  R2 = {r2_score(y_test, baseline):.4f}")
```

```
baseline: RMSE = 0.7231  R2 = -0.0120
```

خطای مدل پایه حدود سه و نیم برابر خطای شبکه است و ضریب تعیین آن تقریباً صفر است.

> [!tip] نکتهٔ عملی
> همیشه عدد مدل را با یک **مدل پایهٔ ساده** مقایسه کنید. عدد RMSE به‌تنهایی نمی‌گوید مدل خوب است یا نه.

---

### ارزیابی در طبقه‌بندی

مدل MNIST-1D بخش اول را دوباره آموزش می‌دهیم.

**گام ۱ — داده‌ها.**

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from mnist1d.data import make_dataset, get_dataset_args

data = make_dataset(get_dataset_args())
x_train = torch.tensor(data["x"], dtype=torch.float32)
y_train = torch.tensor(data["y"])
x_test = torch.tensor(data["x_test"], dtype=torch.float32)
y_test = torch.tensor(data["y_test"])
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=100, shuffle=True)
```

**گام ۲ — آموزش.** همان شبکه و همان تنظیمات بخش اول؛ هر ۵۰ دوره دقت آموزش و آزمون چاپ می‌شود:

```python
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(40, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(), nn.Linear(100, 10))
criterion = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
torch.manual_seed(1)
for epoch in range(1, 151):
    for xb, yb in loader:
        loss = criterion(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 50 == 0:
        with torch.no_grad():
            train_acc = (model(x_train).argmax(1) == y_train).float().mean().item() * 100
            test_acc = (model(x_test).argmax(1) == y_test).float().mean().item() * 100
        print(f"epoch {epoch:3d} | train acc {train_acc:5.1f}% | test acc {test_acc:5.1f}%")
```

```
epoch  50 | train acc  76.8% | test acc  59.3%
epoch 100 | train acc  88.5% | test acc  58.7%
epoch 150 | train acc 100.0% | test acc  62.0%
```

#### دقت و نرخ خطا

**دقت** (Accuracy) نسبت پیش‌بینی‌های درست به کل نمونه‌هاست و **نرخ خطا** برابر یک منهای دقت است. دقت ساده و قابل فهم است، اما نمی‌گوید مدل در **کدام کلاس‌ها** اشتباه می‌کند.

#### معیارهای Precision، Recall و F1

برای هر کلاس سه معیار تعریف می‌شود:

- معیار **Precision**: از همهٔ دفعاتی که مدل گفت «کلاس $c$»، چند درصد درست بود؟
- معیار **Recall**: از همهٔ نمونه‌های واقعی کلاس $c$، مدل چند درصد را پیدا کرد؟
- معیار **F1**: ترکیب این دو (میانگین هارمونیک). فقط وقتی بزرگ است که هر دو بزرگ باشند.

اگر برای کلاس $c$، تعداد پیش‌بینی‌های درست را $\mathrm{TP}$، تعداد نمونه‌هایی که به اشتباه $c$ پیش‌بینی شده‌اند را $\mathrm{FP}$ و تعداد نمونه‌های واقعی $c$ که پیدا نشده‌اند را $\mathrm{FN}$ بنامیم، و Precision را با $P$ و Recall را با $R$ نشان دهیم:

$$
P = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}, \qquad
R = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}, \qquad
F_1 = \frac{2PR}{P + R}
$$

**گام ۳ — گزارش معیارها.** پیش‌بینی‌های دادهٔ آزمون را می‌گیریم و تابع `classification_report` همهٔ این معیارها را برای هر کلاس می‌دهد. ستون `support` تعداد نمونه‌های واقعی هر کلاس است:

```python
from sklearn.metrics import classification_report

with torch.no_grad():
    y_pred = model(x_test).argmax(dim=1)
print(classification_report(y_test, y_pred, digits=3))
```

```
              precision    recall  f1-score   support

           0      0.919     0.892     0.905       102
           1      0.398     0.356     0.376       104
           2      0.464     0.438     0.451        89
           3      0.826     0.896     0.860       106
           4      0.337     0.321     0.329       106
           5      0.425     0.459     0.441        98
           6      0.930     0.939     0.935        99
           7      0.602     0.677     0.637        96
           8      0.789     0.724     0.755        98
           9      0.481     0.490     0.485       102

    accuracy                          0.620      1000
   macro avg      0.617     0.619     0.617      1000
weighted avg      0.618     0.620     0.618      1000
```

کلاس ۴ ضعیف‌ترین کلاس است (F1 حدود ۰٫۳۳) و کلاس ۶ بهترین (F1 حدود ۰٫۹۴). دقت کل ۰٫۶۲ این تفاوت‌ها را نشان نمی‌دهد.

#### ماتریس درهم‌ریختگی

**ماتریس درهم‌ریختگی** (Confusion matrix) جدولی است که درایهٔ سطر $i$ و ستون $j$ آن، تعداد نمونه‌هایی است که کلاس واقعی‌شان $i$ است و مدل آن‌ها را $j$ پیش‌بینی کرده است. قطر اصلی، پیش‌بینی‌های درست است.

**گام ۴ — ماتریس درهم‌ریختگی.**

```python
from sklearn.metrics import confusion_matrix
print(confusion_matrix(y_test, y_pred))     # rows: true class, columns: predicted class
```

```
[[91  0  0  5  0  0  0  6  0  0]
 [ 0 37  9  0 29 14  2  4  0  9]
 [ 1  7 39  2  6 13  1 18  0  2]
 [ 3  0  0 95  2  0  0  2  2  2]
 [ 0 27  5  1 34 17  1  2  4 15]
 [ 0  6 18  2  7 45  0 11  1  8]
 [ 1  3  0  1  1  0 93  0  0  0]
 [ 3  3  9  2  4  7  0 65  1  2]
 [ 0  0  0  4  4  3  0  0 71 16]
 [ 0 10  4  3 14  7  3  0 11 50]]
```

**گام ۵ — نمایش ماتریس به‌صورت نقشهٔ حرارتی** (Heat map). با `normalize="true"` هر سطر بر تعداد نمونه‌های آن کلاس تقسیم می‌شود؛ پس جمع هر سطر ۱ است و عدد روی قطر، همان **Recall** آن کلاس است:

```python
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true", 
                                        values_format=".2f", cmap="Blues", ax=ax)
plt.show()
```

![ماتریس درهم‌ریختگی نرمال‌شده](../img/ch8_confusion_heatmap.png)

- اعداد روی قطر با ستون `recall` گزارش گام ۳ برابرند؛ مثلاً کلاس ۰ برابر ۰٫۸۹ و کلاس ۴ برابر ۰٫۳۲.
- کلاس‌های ۰، ۳ و ۶ تقریباً همیشه درست تشخیص داده می‌شوند (خانه‌های پررنگ روی قطر).
- کلاس‌های ۱ و ۴ با هم **اشتباه گرفته می‌شوند**: ۲۸٪ نمونه‌های کلاس ۱ به‌عنوان ۴ و ۲۵٪ نمونه‌های کلاس ۴ به‌عنوان ۱ پیش‌بینی شده‌اند.

---

### دادهٔ نامتوازن

وقتی یک کلاس خیلی کمیاب است (قطعهٔ معیوب، تراکنش متقلبانه، بیماری نادر)، **دقت کل گمراه‌کننده است**.

> [!example] یک مدل بی‌فایده با دقت ۹۵٪
> از ۱۰۰۰ نمونهٔ آزمون، ۹۵۰ نمونه سالم و ۵۰ نمونه معیوب‌اند. مدلی که **همیشه** «سالم» می‌گوید، دقت $950/1000 = 0.95$ دارد؛ اما هیچ نمونهٔ معیوبی را پیدا نمی‌کند و Recall کلاس معیوب آن صفر است.

در این مسئله‌ها به جای دقت کل، Precision و Recall کلاس کمیاب را گزارش کنید. اگر از دست دادن یک نمونهٔ مثبت پرهزینه است (مثلاً یک عیب)، Recall مهم‌تر است؛ اگر هشدار اشتباه پرهزینه است، Precision مهم‌تر است.

---

### کدام معیار برای کدام مسئله؟

| مسئله و هدف                                   | معیار پیشنهادی                 |
| --------------------------------------------- | ------------------------------ |
| رگرسیون، خطای بزرگ پرهزینه                     | معیار RMSE                      |
| رگرسیون، احتمال وجود دادهٔ پرت                  | معیار MAE                       |
| رگرسیون، مقایسه با مدل پایه                    | ضریب تعیین                      |
| طبقه‌بندی با کلاس‌های متوازن                    | دقت و ماتریس درهم‌ریختگی        |
| طبقه‌بندی نامتوازن، پیدا کردن موارد مثبت مهم است | معیار Recall (و F1)             |
| طبقه‌بندی، هشدار اشتباه پرهزینه است             | معیار Precision (و F1)          |

---

### نمونه سؤالات

**سؤال ۱ (محاسباتی).** مقادیر واقعی $y = [2, 4, 6, 8]$ و پیش‌بینی‌ها $\hat{y} = [3, 4, 5, 10]$ است. معیارهای MSE، RMSE، MAE و ضریب تعیین را حساب کنید.

> [!success]- پاسخ
> خطاها $[-1, 0, 1, -2]$ هستند:
>
> $$
> \mathrm{MSE} = \frac{1 + 0 + 1 + 4}{4} = 1.5, \qquad \mathrm{RMSE} \approx 1.225, \qquad \mathrm{MAE} = \frac{1 + 0 + 1 + 2}{4} = 1
> $$
>
> میانگین مقادیر واقعی ۵ است:
>
> $$
> R^2 = 1 - \frac{6}{9 + 1 + 1 + 9} = 0.7
> $$

**سؤال ۲ (محاسباتی).** یک طبقه‌بند دوکلاسه روی ۲۰۰ نمونهٔ آزمون این نتایج را داده است: ۴۰ مثبت درست، ۱۰ منفی کاذب، ۲۰ مثبت کاذب و ۱۳۰ منفی درست. دقت، Precision، Recall و F1 را حساب کنید.

> [!success]- پاسخ
> - دقت: $(40 + 130)/200 = 0.85$
> - معیار Precision: $40/60 \approx 0.667$
> - معیار Recall: $40/50 = 0.8$
> - معیار F1: $2 \times 0.667 \times 0.8 / 1.467 \approx 0.727$

**سؤال ۳ (مفهومی).** برای هر مسئله، مهم‌ترین معیار را انتخاب کنید:
۱. تشخیص قطعهٔ معیوب در خط تولید، که از دست دادن یک قطعهٔ معیوب پرهزینه است.
۲. فیلتر هرزنامه، که نباید نامهٔ مهمی به اشتباه هرزنامه شناخته شود.
۳. پیش‌بینی مصرف برق فردا، با داده‌هایی که گاهی خطای ثبت دارند.

> [!success]- پاسخ
> ۱. معیار Recall کلاس معیوب.
> ۲. معیار Precision کلاس هرزنامه.
> ۳. معیار MAE، چون در برابر داده‌های پرت مقاوم‌تر است.

**سؤال ۴ (درک کد).** در گام ۴ رگرسیون، ضریب تعیین مدل پایه تقریباً صفر شد. چرا این نتیجه قابل انتظار بود؟

> [!success]- پاسخ
> ضریب تعیین مدل را با پیش‌بینی همیشگی میانگین مقایسه می‌کند. مدل پایه دقیقاً همین کار را می‌کند؛ پس بهتر از آن نیست و ضریب تعیینش نزدیک صفر است (کمی منفی، چون میانگین دادهٔ آموزش با میانگین دادهٔ آزمون دقیقاً برابر نیست).

**سؤال ۵ (مفهومی).** مدلی روی داده‌ای با ۹۸٪ نمونهٔ سالم و ۲٪ نمونهٔ معیوب، دقت ۹۸٪ دارد. آیا این مدل خوب است؟ چه عددی را باید بررسی کنید؟

> [!success]- پاسخ
> معلوم نیست. مدلی که همیشه «سالم» بگوید هم دقت ۹۸٪ دارد. باید Recall و Precision کلاس معیوب (یا ماتریس درهم‌ریختگی) را بررسی کرد.
