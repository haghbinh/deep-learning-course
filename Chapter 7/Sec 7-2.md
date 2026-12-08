# فصل ۷: گرادیان‌ها و مقداردهی اولیه ادامه...
## بخش 2-7
---
## بخش دوم: تعریف مسئله و الگوریتم پس‌انتشار

در بخش اول دیدیم چگونه از یک عدد نسبت به یک بردار یا ماتریس مشتق بگیریم و قاعدهٔ زنجیره‌ای را برای بردارها بنویسیم. در این بخش مسئلهٔ اصلی فصل را تعریف می‌کنیم، یعنی محاسبهٔ گرادیان زیان نسبت به همهٔ پارامترهای یک شبکهٔ عمیق، و الگوریتم **پس‌انتشار** (Backpropagation) را معرفی می‌کنیم که این کار را به‌طور کارآمد انجام می‌دهد.

### شبکهٔ عمیق در حالت کلی

یک شبکهٔ عصبی عمیق با $K$ لایهٔ پنهان را در نظر بگیرید. ورودی $\mathbf{x} \in \mathbb{R}^{D_i}$ است، لایهٔ پنهان $k$-ام $D_k$ واحد دارد و خروجی $\mathbf{f} \in \mathbb{R}^{D_o}$ است. شبکه را لایه به لایه می‌نویسیم:

$$
\begin{aligned}
\mathbf{f}_0 &= \boldsymbol{\beta}_0 + \boldsymbol{\Omega}_0 \mathbf{x} \\
\mathbf{h}_k &= \mathbf{a}\big[\mathbf{f}_{k-1}\big] && k = 1, \dots, K \\
\mathbf{f}_k &= \boldsymbol{\beta}_k + \boldsymbol{\Omega}_k \mathbf{h}_k && k = 1, \dots, K
\end{aligned}
$$

و خروجی شبکه $\mathbf{f}[\mathbf{x}, \boldsymbol{\phi}] = \mathbf{f}_K$ است.

> [!info] نمادگذاری
> - بردار $\mathbf{f}_k$ **پیش‌فعال‌سازی** (Pre-activation) است: ترکیب خطی ورودی لایه، پیش از اعمال تابع فعال‌سازی.
> - بردار $\mathbf{h}_k$ **فعال‌سازی** (Activation) یا **واحدهای پنهان** لایهٔ $k$ است: نتیجهٔ اعمال تابع فعال‌سازی $\mathbf{a}[\cdot]$ (مثلاً ReLU) به‌صورت عنصربه‌عنصر.
> - بردار $\boldsymbol{\beta}_k$ **بایاس** و ماتریس $\boldsymbol{\Omega}_k$ **وزن** لایه است.

ابعاد هر جزء:

| جزء                                                                                         | ابعاد                                                  |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| ورودی $\mathbf{x}$                                                                          | بردار با $D_i$ درایه                                   |
| لایهٔ پنهان $\mathbf{h}_k$                                                                  | بردار با $D_k$ درایه                                   |
| پارامترهای لایهٔ اول: $\boldsymbol{\Omega}_0$ و $\boldsymbol{\beta}_0$                      | ماتریس $D_1 \times D_i$ و بردار با $D_1$ درایه         |
| پارامترهای میانی: $\boldsymbol{\Omega}_k$ و $\boldsymbol{\beta}_k$ برای $k = 1, \dots, K-1$ | ماتریس $D_{k+1} \times D_k$ و بردار با $D_{k+1}$ درایه |
| پارامترهای لایهٔ آخر: $\boldsymbol{\Omega}_K$ و $\boldsymbol{\beta}_K$                      | ماتریس $D_o \times D_K$ و بردار با $D_o$ درایه         |

همهٔ پارامترهای شبکه را در یک مجموعه جمع می‌کنیم:

$$
\boldsymbol{\phi} = \big\{\boldsymbol{\beta}_0, \boldsymbol{\Omega}_0, \; \boldsymbol{\beta}_1, \boldsymbol{\Omega}_1, \; \dots, \; \boldsymbol{\beta}_K, \boldsymbol{\Omega}_K\big\}
$$

### زیان و گرادیان‌های موردنیاز

برای مجموعهٔ آموزش $\{\mathbf{x}_i, \mathbf{y}_i\}_{i=1}^{I}$، تابع زیان مجموع زیان تک‌تک نمونه‌هاست:

$$
L[\boldsymbol{\phi}] = \sum_{i=1}^{I} \ell_i = \sum_{i=1}^{I} \ell\big[\mathbf{f}[\mathbf{x}_i, \boldsymbol{\phi}], \mathbf{y}_i\big]
$$

مشتق مجموع برابر مجموع مشتق‌هاست؛ پس گرادیان زیان کل (یا زیان یک دسته در SGD) از جمع گرادیان تک‌تک نمونه‌ها به دست می‌آید:

$$
\frac{\partial L}{\partial \boldsymbol{\phi}} = \sum_{i=1}^{I} \frac{\partial \ell_i}{\partial \boldsymbol{\phi}}
$$

بنابراین کافی است مسئله را برای **یک** نمونه حل کنیم. از این به بعد اندیس $i$ را حذف می‌کنیم و زیان یک نمونه را $\ell$ می‌نامیم. **مسئلهٔ این فصل** محاسبهٔ مشتق‌های زیر برای همهٔ لایه‌هاست:

$$
\frac{\partial \ell}{\partial \boldsymbol{\beta}_k}, \quad \frac{\partial \ell}{\partial \boldsymbol{\Omega}_k}, \qquad k = 0, 1, \dots, K
$$

> [!note] ابعاد و معنای مشتق‌ها
> طبق بخش اول، مشتق یک عدد نسبت به یک بردار یا ماتریس، هم‌اندازهٔ همان بردار یا ماتریس است:
> - مشتق $\partial \ell / \partial \boldsymbol{\beta}_k$ برداری هم‌اندازهٔ $\boldsymbol{\beta}_k$ است که درایهٔ $m$-ام آن $\partial \ell / \partial \beta_{km}$ است.
> - مشتق $\partial \ell / \partial \boldsymbol{\Omega}_k$ ماتریسی هم‌اندازهٔ $\boldsymbol{\Omega}_k$ است که درایهٔ $(m, n)$ آن $\partial \ell / \partial \omega_{kmn}$ است.
>
> هر یک از این مشتق‌ها می‌گوید اگر پارامتر متناظر را کمی تغییر دهیم، زیان چقدر و در چه جهتی تغییر می‌کند؛ همان اطلاعاتی که گرادیان کاهشی برای به‌روزرسانی لازم دارد.

> [!question] چرا این مسئله دشوار است؟
> هر پارامتر فقط روی لایهٔ خودش اثر مستقیم دارد، اما اثر آن از طریق **همهٔ لایه‌های بعدی** به زیان می‌رسد. برای مثال $\boldsymbol{\Omega}_0$ روی $\mathbf{f}_0$ اثر می‌گذارد، $\mathbf{f}_0$ روی $\mathbf{h}_1$، $\mathbf{h}_1$ روی $\mathbf{f}_1$ و ... تا $\ell$. هرچه پارامتر به ورودی نزدیک‌تر باشد، زنجیرهٔ اثر طولانی‌تر است. از طرف دیگر، تعداد پارامترها بسیار زیاد است؛ پس به روشی نیاز داریم که همهٔ این مشتق‌ها را **یک‌جا و کارآمد** حساب کند.


---

### ایدهٔ کلیدی: محاسبه از آخر به اول

شکل زیر زنجیرهٔ محاسبات را برای یک شبکه با سه لایهٔ پنهان نشان می‌دهد. هر جفت پارامتر $\boldsymbol{\beta}_k, \boldsymbol{\Omega}_k$ (بنفش) فقط روی پیش‌فعال‌سازی $\mathbf{f}_k$ اثر مستقیم دارد و اثرش از مسیر گره‌های سمت راست به زیان $\ell$ (قرمز) می‌رسد.

![زنجیرهٔ محاسبات در شبکهٔ سه‌لایه](../img/ch7_network_chain.png)

دو مشاهده، کل الگوریتم را می‌سازد:

1. اگر بدانیم زیان نسبت به $\mathbf{f}_k$ چقدر حساس است، یعنی $\partial \ell / \partial \mathbf{f}_k$ را داشته باشیم، مشتق نسبت به پارامترهای همان لایه ($\boldsymbol{\beta}_k$ و $\boldsymbol{\Omega}_k$) با یک محاسبهٔ **محلی** و ساده به دست می‌آید؛ چون این پارامترها فقط از طریق $\mathbf{f}_k$ روی زیان اثر دارند.
2. پیش‌فعال‌سازی $\mathbf{f}_{k-1}$ فقط از طریق $\mathbf{h}_k$ و سپس $\mathbf{f}_k$ روی زیان اثر دارد. پس اگر $\partial \ell / \partial \mathbf{f}_k$ را داشته باشیم، $\partial \ell / \partial \mathbf{f}_{k-1}$ هم با یک گام محلی (عبور از تابع فعال‌سازی و لایهٔ خطی) به دست می‌آید.

بنابراین از آخر شبکه شروع می‌کنیم: ابتدا $\partial \ell / \partial \mathbf{f}_K$، سپس $\partial \ell / \partial \mathbf{f}_{K-1}$ و ... تا $\partial \ell / \partial \mathbf{f}_0$. در هر مرحله هم مشتق پارامترهای همان لایه را حساب می‌کنیم. هیچ محاسبه‌ای تکرار نمی‌شود.

---

### الگوریتم پس‌انتشار

برای شبکه‌ای با تابع فعال‌سازی ReLU، الگوریتم پس‌انتشار برای یک نمونهٔ آموزش سه گام دارد. برای یکسان بودن نمادها، ورودی را $\mathbf{h}_0 = \mathbf{x}$ می‌نامیم.

> [!tip] الگوریتم پس‌انتشار
> **گام ۱ — گذر رو به جلو** (Forward pass). شبکه را اجرا کن و همهٔ پیش‌فعال‌سازی‌ها و فعال‌سازی‌ها را **ذخیره کن**:
> $$
> \mathbf{f}_k = \boldsymbol{\beta}_k + \boldsymbol{\Omega}_k \mathbf{h}_k, \qquad \mathbf{h}_{k+1} = \mathbf{a}\big[\mathbf{f}_k\big], \qquad k = 0, 1, \dots, K
> $$
> سپس زیان $\ell\big[\mathbf{f}_K, \mathbf{y}\big]$ را حساب کن.
>
> **گام ۲ — گذر رو به عقب روی پیش‌فعال‌سازی‌ها** (Backward pass). مشتق زیان نسبت به خروجی را حساب کن؛ برای زیان کمترین مربعات $\partial \ell / \partial \mathbf{f}_K = 2(\mathbf{f}_K - \mathbf{y})$. سپس برای $k = K, K-1, \dots, 1$:
> $$
> \frac{\partial \ell}{\partial \mathbf{f}_{k-1}} = \mathbb{I}\big[\mathbf{f}_{k-1} > 0\big] \odot \left( \boldsymbol{\Omega}_k^T \, \frac{\partial \ell}{\partial \mathbf{f}_k} \right)
> $$
>
> **گام ۳ — مشتق نسبت به پارامترها.** برای $k = 0, 1, \dots, K$:
> $$
> \frac{\partial \ell}{\partial \boldsymbol{\beta}_k} = \frac{\partial \ell}{\partial \mathbf{f}_k}, \qquad
> \frac{\partial \ell}{\partial \boldsymbol{\Omega}_k} = \frac{\partial \ell}{\partial \mathbf{f}_k} \, \mathbf{h}_k^T
> $$

> [!info] پیوند با بخش اول
> - عبارت $\boldsymbol{\Omega}_k^T \, \partial \ell / \partial \mathbf{f}_k$ از ژاکوبی لایهٔ خطی می‌آید: ژاکوبی $\mathbf{f}_k$ نسبت به $\mathbf{h}_k$ برابر $\boldsymbol{\Omega}_k^T$ است (مثال ۴ بخش اول)؛ یعنی مشتق، در خلاف جهت گذر رو به جلو، از لایهٔ خطی عبور می‌کند.
> - عبارت $\mathbb{I}[\mathbf{f}_{k-1} > 0] \odot (\cdot)$ همان ضرب در ژاکوبی قطری ReLU است (مثال ۵ بخش اول)؛ یعنی مشتق فقط از واحدهایی عبور می‌کند که فعال بوده‌اند.
> - عبارت $(\partial \ell / \partial \mathbf{f}_k)\, \mathbf{h}_k^T$ ضرب بیرونی است که مشتق زیان نسبت به ماتریس وزن یک لایهٔ خطی را می‌دهد (مثال ۷ بخش اول)؛ ابعاد آن دقیقاً ابعاد $\boldsymbol{\Omega}_k$ است.
>
> اثبات کامل هر سه گام، با کنار هم گذاشتن این قواعد و قاعدهٔ زنجیره‌ای، در بخش سوم آمده است.

> [!success] هزینهٔ الگوریتم
> گام ۱ یک بار اجرای شبکه است. گام‌های ۲ و ۳ هم تقریباً همان تعداد ضرب ماتریسی را دارند. پس هزینهٔ محاسبهٔ **همهٔ** مشتق‌ها در حد دو تا سه بار اجرای شبکه است، هر قدر هم تعداد پارامترها زیاد باشد. بهای آن **حافظه** است: همهٔ $\mathbf{f}_k$ و $\mathbf{h}_k$ گذر رو به جلو باید تا پایان گذر رو به عقب نگه داشته شوند.

برای شبکهٔ سه‌لایهٔ شکل بالا ($K = 3$)، گام ۲ از $\partial \ell / \partial \mathbf{f}_3$ شروع می‌شود و سه بار تکرار می‌شود تا به ترتیب $\partial \ell / \partial \mathbf{f}_2$، $\partial \ell / \partial \mathbf{f}_1$ و $\partial \ell / \partial \mathbf{f}_0$ به دست آیند. گام ۳ برای هر چهار لایه، از همین بردارها و فعال‌سازی‌های ذخیره‌شدهٔ $\mathbf{h}_0 = \mathbf{x}, \mathbf{h}_1, \mathbf{h}_2, \mathbf{h}_3$ استفاده می‌کند.

---

### مثال: اجرای الگوریتم روی یک شبکهٔ کم‌عمق

الگوریتم را روی ساده‌ترین شبکه اجرا می‌کنیم: یک لایهٔ پنهان ($K = 1$) و همهٔ کمیت‌ها اسکالر ($D_i = D_1 = D_o = 1$). در این حالت ماتریس‌ها و بردارها عدد می‌شوند، ترانهاده و ضرب بیرونی همان ضرب معمولی است و $\mathbb{I}[f_0 > 0]$ همان مشتق ReLU، یعنی $a'[f_0]$ است. شبکه و زیان:

$$
f_0 = \beta_0 + \omega_0 x, \qquad h_1 = a[f_0], \qquad f_1 = \beta_1 + \omega_1 h_1, \qquad \ell = (f_1 - y)^2
$$

نمونهٔ آموزش $(x, y) = (2, 1)$ و پارامترها $\beta_0 = -1$، $\omega_0 = 1.5$، $\beta_1 = 0.5$ و $\omega_1 = -0.5$ هستند.

> [!example] گام ۱ — گذر رو به جلو
> - پیش‌فعال‌سازی لایهٔ اول: $f_0 = -1 + 1.5 \times 2 = 2$
> - فعال‌سازی: $h_1 = \text{ReLU}[2] = 2$
> - خروجی: $f_1 = 0.5 + (-0.5) \times 2 = -0.5$
> - زیان: $\ell = (-0.5 - 1)^2 = 2.25$

> [!example] گام ۲ — گذر رو به عقب روی پیش‌فعال‌سازی‌ها
> - شروع از خروجی: $\partial \ell / \partial f_1 = 2(f_1 - y) = 2(-0.5 - 1) = -3$
> - عبور از لایهٔ خطی و ReLU: چون $f_0 = 2 > 0$، داریم $\mathbb{I}[f_0 > 0] = 1$ و $\partial \ell / \partial f_0 = 1 \times (\omega_1 \times (-3)) = (-0.5)(-3) = 1.5$

> [!example] گام ۳ — مشتق نسبت به پارامترها
> - لایهٔ خروجی: $\partial \ell / \partial \beta_1 = \partial \ell / \partial f_1 = -3$ و $\partial \ell / \partial \omega_1 = (\partial \ell / \partial f_1)\, h_1 = -3 \times 2 = -6$
> - لایهٔ اول (با $h_0 = x$): $\partial \ell / \partial \beta_0 = \partial \ell / \partial f_0 = 1.5$ و $\partial \ell / \partial \omega_0 = (\partial \ell / \partial f_0)\, x = 1.5 \times 2 = 3$

> [!note] جمله‌های مشترک
> عدد $-3$ (یعنی $\partial \ell / \partial f_1$) در محاسبهٔ **همهٔ** مشتق‌ها استفاده شد و عدد $1.5$ (یعنی $\partial \ell / \partial f_0$) در هر دو مشتق لایهٔ اول. اگر هر مشتق را جداگانه با قاعدهٔ زنجیره‌ای می‌نوشتیم، این عددها را بارها از نو حساب می‌کردیم؛ پس‌انتشار هر کدام را فقط **یک بار** حساب می‌کند.

این اعداد را با مشتق‌گیری خودکار PyTorch بررسی می‌کنیم. ابتدا داده و پارامترها را تعریف می‌کنیم؛ گزینهٔ `requires_grad=True` یعنی PyTorch مشتق زیان نسبت به این تانسورها را حساب کند:

```python
import torch

x, y = torch.tensor(2.0), torch.tensor(1.0)                  # one training pair
beta0 = torch.tensor(-1.0, requires_grad=True)
omega0 = torch.tensor(1.5, requires_grad=True)
beta1 = torch.tensor(0.5, requires_grad=True)
omega1 = torch.tensor(-0.5, requires_grad=True)
```

گذر رو به جلو، دقیقاً مطابق گام ۱:

```python
f0 = beta0 + omega0 * x          # pre-activation
h1 = torch.relu(f0)              # hidden unit
f = beta1 + omega1 * h1          # network output
loss = (f - y) ** 2
print(f"f0={f0.item()}, h1={h1.item()}, f={f.item()}, loss={loss.item()}")
```

```
f0=2.0, h1=2.0, f=-0.5, loss=2.25
```

و گام‌های ۲ و ۳ با یک فراخوانی دستور `backward`:

```python
loss.backward()
for name, p in [("beta1", beta1), ("omega1", omega1), ("beta0", beta0), ("omega0", omega0)]:
    print(f"dl/d{name:6s} = {p.grad.item()}")
```

```
dl/dbeta1  = -3.0
dl/domega1 = -6.0
dl/dbeta0  = 1.5
dl/domega0 = 3.0
```

هر چهار عدد با محاسبهٔ دستی یکسان است. در واقع دستور `backward` همین الگوریتم را اجرا می‌کند.

---

### نمونه سؤالات

**سؤال ۱ (مفهومی).** سه گام الگوریتم پس‌انتشار را به ترتیب نام ببرید. چرا مقادیر $\mathbf{f}_k$ و $\mathbf{h}_k$ در گام ۱ باید ذخیره شوند؟

> [!success]- پاسخ
> گذر رو به جلو، گذر رو به عقب روی پیش‌فعال‌سازی‌ها، و محاسبهٔ مشتق نسبت به پارامترها. در گام ۲ به $\mathbb{I}[\mathbf{f}_{k-1} > 0]$ و در گام ۳ به $\mathbf{h}_k$ نیاز داریم؛ اگر ذخیره نشده باشند باید شبکه را دوباره اجرا کنیم.

**سؤال ۲ (محاسباتی).** در شبکهٔ کم‌عمق مثال بالا، نمونهٔ $(x, y) = (1, 0)$ و پارامترهای $\beta_0 = -2$، $\omega_0 = 1$، $\beta_1 = 0.5$ و $\omega_1 = 3$ را در نظر بگیرید. سه گام الگوریتم را اجرا کنید. چه نکته‌ای دربارهٔ مشتق پارامترهای لایهٔ اول می‌بینید؟

> [!success]- پاسخ
> - گام ۱: $f_0 = -2 + 1 = -1$، $h_1 = \text{ReLU}[-1] = 0$، $f_1 = 0.5 + 3 \times 0 = 0.5$ و $\ell = 0.25$.
> - گام ۲: $\partial \ell / \partial f_1 = 2(0.5 - 0) = 1$؛ چون $f_0 < 0$، $\mathbb{I}[f_0 > 0] = 0$ و $\partial \ell / \partial f_0 = 0$.
> - گام ۳: $\partial \ell / \partial \beta_1 = 1$، $\partial \ell / \partial \omega_1 = 1 \times 0 = 0$، $\partial \ell / \partial \beta_0 = 0$ و $\partial \ell / \partial \omega_0 = 0$.
>
> چون واحد پنهان برای این نمونه **غیرفعال** است ($f_0 < 0$)، هیچ مشتقی از آن عبور نمی‌کند و این نمونه پارامترهای لایهٔ اول را تغییر نمی‌دهد.

**سؤال ۳ (محاسباتی).** شبکه‌ای با $D_i = 784$، یک لایهٔ پنهان با $D_1 = 100$ واحد و $D_o = 10$ خروجی داریم ($K = 1$). ابعاد بردارها و ماتریس‌های زیر را بنویسید: $\partial \ell / \partial \mathbf{f}_1$، $\partial \ell / \partial \mathbf{f}_0$، $\partial \ell / \partial \boldsymbol{\Omega}_1$ و $\partial \ell / \partial \boldsymbol{\Omega}_0$.

> [!success]- پاسخ
> هر مشتق هم‌اندازهٔ کمیتی است که نسبت به آن مشتق گرفته شده: بردار $\partial \ell / \partial \mathbf{f}_1$ با ۱۰ درایه، بردار $\partial \ell / \partial \mathbf{f}_0$ با ۱۰۰ درایه، ماتریس $\partial \ell / \partial \boldsymbol{\Omega}_1$ با ابعاد $10 \times 100$ و ماتریس $\partial \ell / \partial \boldsymbol{\Omega}_0$ با ابعاد $100 \times 784$. برای نمونه، $(\partial \ell / \partial \mathbf{f}_0)\, \mathbf{x}^T$ ضرب بیرونی یک بردار ۱۰۰تایی و یک بردار ۷۸۴تایی است.

**سؤال ۴ (مفهومی).** برای شبکه‌ای با یک میلیون پارامتر، هزینهٔ محاسبهٔ همهٔ مشتق‌ها با پس‌انتشار در حد چند بار اجرای شبکه است؟ پس‌انتشار در عوض چه هزینه‌ای دارد؟

> [!success]- پاسخ
> در حد دو تا سه بار اجرای شبکه، مستقل از تعداد پارامترها: گام ۱ یک بار اجرای شبکه است و گام‌های ۲ و ۳ تقریباً همان تعداد ضرب ماتریسی را دارند. هزینهٔ پس‌انتشار **حافظه** است: همهٔ مقادیر میانی گذر رو به جلو باید نگه داشته شوند.
