# فصل ۷: گرادیان‌ها و مقداردهی اولیه ادامه...
## بخش 3-7
---
## بخش سوم: جزئیات پس‌انتشار و مثال‌ها

در بخش اول الگوریتم پس‌انتشار را بدون اثبات معرفی کردیم و در بخش دوم ابزار لازم، یعنی مشتق‌گیری برداری و ماتریسی، را دیدیم. در این بخش ابتدا با همین ابزار نشان می‌دهیم چرا گام‌های الگوریتم درست‌اند، سپس الگوریتم را روی دو مثال اجرا می‌کنیم و در پایان می‌بینیم PyTorch چگونه همین کار را به‌طور خودکار انجام می‌دهد.

> [!tip] یادآوری: الگوریتم پس‌انتشار
> 1. **گذر رو به جلو:** $\mathbf{f}_k = \boldsymbol{\beta}_k + \boldsymbol{\Omega}_k \mathbf{h}_k$ و $\mathbf{h}_{k+1} = \mathbf{a}[\mathbf{f}_k]$ را برای $k = 0, \dots, K$ حساب و ذخیره کن ($\mathbf{h}_0 = \mathbf{x}$).
> 2. **گذر رو به عقب:** از $\partial \ell / \partial \mathbf{f}_K$ شروع کن و برای $k = K, \dots, 1$ قرار بده $\dfrac{\partial \ell}{\partial \mathbf{f}_{k-1}} = \mathbb{I}[\mathbf{f}_{k-1} > 0] \odot \Big(\boldsymbol{\Omega}_k^T \dfrac{\partial \ell}{\partial \mathbf{f}_k}\Big)$.
> 3. **مشتق پارامترها:** $\dfrac{\partial \ell}{\partial \boldsymbol{\beta}_k} = \dfrac{\partial \ell}{\partial \mathbf{f}_k}$ و $\dfrac{\partial \ell}{\partial \boldsymbol{\Omega}_k} = \dfrac{\partial \ell}{\partial \mathbf{f}_k}\, \mathbf{h}_k^T$.

---

### اثبات گام ۲: عبور مشتق از یک لایه

پیش‌فعال‌سازی $\mathbf{f}_{k-1}$ فقط از یک مسیر روی زیان اثر دارد: ابتدا $\mathbf{h}_k = \mathbf{a}[\mathbf{f}_{k-1}]$ را می‌سازد، سپس $\mathbf{h}_k$ پیش‌فعال‌سازی $\mathbf{f}_k = \boldsymbol{\beta}_k + \boldsymbol{\Omega}_k \mathbf{h}_k$ را می‌سازد و بقیهٔ شبکه فقط از $\mathbf{f}_k$ استفاده می‌کند.

**قاعدهٔ زنجیره‌ای در حالت کلی.** برای زنجیرهٔ $\mathbf{f}_{k-1} \rightarrow \mathbf{h}_k \rightarrow \mathbf{f}_k \rightarrow \ell$، ژاکوبی‌ها به ترتیب از ورودی به خروجی در هم ضرب می‌شوند:

$$
\frac{\partial \ell}{\partial \mathbf{f}_{k-1}} = \frac{\partial \mathbf{h}_k}{\partial \mathbf{f}_{k-1}}\; \frac{\partial \mathbf{f}_k}{\partial \mathbf{h}_k}\; \frac{\partial \ell}{\partial \mathbf{f}_k}
$$

**جایگذاری.** دو ژاکوبی اول را در بخش دوم حساب کردیم:

- ژاکوبی لایهٔ خطی (مثال ۴ بخش دوم): $\partial \mathbf{f}_k / \partial \mathbf{h}_k = \boldsymbol{\Omega}_k^T$؛ بایاس $\boldsymbol{\beta}_k$ در آن نقشی ندارد.
- ژاکوبی تابع فعال‌سازی درایه‌به‌درایه (مثال ۵ بخش دوم): $\partial \mathbf{h}_k / \partial \mathbf{f}_{k-1} = \mathrm{diag}\big[\mathbf{a}'[\mathbf{f}_{k-1}]\big]$.

بنابراین

$$
\frac{\partial \ell}{\partial \mathbf{f}_{k-1}} = \mathrm{diag}\big[\mathbf{a}'[\mathbf{f}_{k-1}]\big]\; \boldsymbol{\Omega}_k^T\; \frac{\partial \ell}{\partial \mathbf{f}_k} = \mathbf{a}'[\mathbf{f}_{k-1}] \odot \left(\boldsymbol{\Omega}_k^T\, \frac{\partial \ell}{\partial \mathbf{f}_k}\right)
$$

تساوی دوم از اینجا می‌آید که ضرب یک ماتریس قطری در یک بردار، همان ضرب درایه‌به‌درایهٔ قطر آن در بردار است. برای ReLU، مشتق $\mathbf{a}'[\mathbf{f}]$ همان $\mathbb{I}[\mathbf{f} > 0]$ است و رابطهٔ گام ۲ به دست می‌آید.

> [!note] برای هر تابع فعال‌سازی
> اثبات بالا به ReLU وابسته نیست. برای هر تابع فعال‌سازی درایه‌به‌درایه، گام ۲ به این شکل است:
> $$
> \frac{\partial \ell}{\partial \mathbf{f}_{k-1}} = \mathbf{a}'[\mathbf{f}_{k-1}] \odot \left(\boldsymbol{\Omega}_k^T\, \frac{\partial \ell}{\partial \mathbf{f}_k}\right)
> $$
> فقط مشتق تابع فعال‌سازی عوض می‌شود؛ مثلاً برای سیگموید $\mathbf{a}' = \mathbf{a}\,(1 - \mathbf{a})$ و برای $\tanh$، $\mathbf{a}' = 1 - \mathbf{a}^2$.

---

### اثبات گام ۳: مشتق نسبت به پارامترهای یک لایه

پارامترهای $\boldsymbol{\beta}_k$ و $\boldsymbol{\Omega}_k$ فقط در $\mathbf{f}_k = \boldsymbol{\beta}_k + \boldsymbol{\Omega}_k \mathbf{h}_k$ ظاهر می‌شوند. در بخش دوم (مشتق یک عدد نسبت به یک ماتریس) دقیقاً همین حالت را بررسی کردیم: با داشتن $\partial \ell / \partial \mathbf{f}_k$،

$$
\frac{\partial \ell}{\partial \boldsymbol{\beta}_k} = \frac{\partial \ell}{\partial \mathbf{f}_k}, \qquad
\frac{\partial \ell}{\partial \boldsymbol{\Omega}_k} = \frac{\partial \ell}{\partial \mathbf{f}_k}\, \mathbf{h}_k^T
$$

> [!info] شهود ضرب بیرونی
> درایهٔ $(m, n)$ ماتریس $\partial \ell / \partial \boldsymbol{\Omega}_k$ برابر $(\partial \ell / \partial f_{km})\, h_{kn}$ است. وزن $\omega_{kmn}$ واحد $n$ از لایهٔ قبل را به واحد $m$ وصل می‌کند؛ پس مشتق آن به دو چیز بستگی دارد: زیان چقدر به واحد $m$ حساس است و واحد $n$ چقدر فعال بوده است. اگر $h_{kn} = 0$ باشد (مثلاً یک واحد ReLU خاموش)، هیچ‌یک از وزن‌های خروجی از آن واحد در این نمونه تغییر نمی‌کنند.

---

### نقطهٔ شروع: مشتق زیان نسبت به خروجی

گام ۲ با $\partial \ell / \partial \mathbf{f}_K$ شروع می‌شود که فقط به تابع زیان بستگی دارد:

- **کمترین مربعات** $\ell = \|\mathbf{f}_K - \mathbf{y}\|^2$ (مثال ۳ بخش دوم): $\partial \ell / \partial \mathbf{f}_K = 2(\mathbf{f}_K - \mathbf{y})$.
- **آنتروپی متقاطع** برای طبقه‌بندی با سافت‌مکس و کلاس درست $c$، یعنی $\ell = -\log \big(\text{softmax}[\mathbf{f}_K]\big)_c$: مشتق برابر $\text{softmax}[\mathbf{f}_K] - \mathbf{e}_c$ است که $\mathbf{e}_c$ برداری است که فقط درایهٔ $c$-ام آن ۱ است.

> [!example] مثال: آنتروپی متقاطع
> فرض کنید سه کلاس داریم، $\mathbf{f}_K = [2, 1, 0]^T$ و کلاس درست اولی است. سافت‌مکس برابر $[0.6652, 0.2447, 0.0900]^T$ است، پس
> $$
> \frac{\partial \ell}{\partial \mathbf{f}_K} = [0.6652 - 1, \; 0.2447, \; 0.0900]^T = [-0.3348, \; 0.2447, \; 0.0900]^T
> $$
> علامت منفی برای کلاس درست یعنی گرادیان کاهشی امتیاز آن را **بالا** می‌برد و امتیاز کلاس‌های نادرست را پایین.

در هر دو حالت، مشتق شکل ساده‌ای دارد: «پیش‌بینی منهای هدف». بقیهٔ الگوریتم برای هر تابع زیانی یکسان است.

---

### مثال ۱: یک شبکهٔ اسکالر با توابع فعال‌سازی مختلف

برای دیدن همهٔ جزئیات با عدد، شبکه‌ای را در نظر می‌گیریم که همهٔ کمیت‌هایش اسکالرند ولی سه لایهٔ پنهان با سه تابع فعال‌سازی متفاوت ($\sin$، $\exp$ و $\cos$) دارد:

$$
f[x, \boldsymbol{\phi}] = \beta_3 + \omega_3 \cos\Big[\beta_2 + \omega_2 \exp\big[\beta_1 + \omega_1 \sin[\beta_0 + \omega_0 x]\big]\Big]
$$

با زیان $\ell = (f - y)^2$. این شبکه کاربرد عملی ندارد، اما چون هر لایه تابع فعال‌سازی خودش را دارد، نشان می‌دهد که الگوریتم برای هر تابع فعال‌سازی کار می‌کند. داده $(x, y) = (0.8, 1.0)$ و پارامترها:

| لایه | $k = 0$ | $k = 1$ | $k = 2$ | $k = 3$ |
| --- | --- | --- | --- | --- |
| بایاس $\beta_k$ | $1.0$ | $-0.2$ | $0.3$ | $0.1$ |
| وزن $\omega_k$ | $0.5$ | $1.0$ | $-0.6$ | $2.0$ |

**گام ۱ — گذر رو به جلو.** هر مقدار را حساب و ذخیره می‌کنیم:

| محاسبه | مقدار |
| --- | --- |
| پیش‌فعال‌سازی $f_0 = \beta_0 + \omega_0 x$ | $1.4000$ |
| فعال‌سازی $h_1 = \sin[f_0]$ | $0.9854$ |
| پیش‌فعال‌سازی $f_1 = \beta_1 + \omega_1 h_1$ | $0.7854$ |
| فعال‌سازی $h_2 = \exp[f_1]$ | $2.1934$ |
| پیش‌فعال‌سازی $f_2 = \beta_2 + \omega_2 h_2$ | $-1.0160$ |
| فعال‌سازی $h_3 = \cos[f_2]$ | $0.5267$ |
| خروجی $f_3 = \beta_3 + \omega_3 h_3$ | $1.1535$ |
| زیان $\ell = (f_3 - y)^2$ | $0.0236$ |

**گام ۲ — گذر رو به عقب.** در حالت اسکالر، رابطهٔ گام ۲ به $\partial \ell / \partial f_{k-1} = a'[f_{k-1}]\; \omega_k\; \partial \ell / \partial f_k$ تبدیل می‌شود. مشتق‌های توابع فعال‌سازی: $\sin' = \cos$، $\exp' = \exp$ و $\cos' = -\sin$.

| محاسبه | مقدار |
| --- | --- |
| شروع: $\partial \ell / \partial f_3 = 2(f_3 - y)$ | $0.3070$ |
| عبور از $\cos$: $\partial \ell / \partial f_2 = -\sin[f_2]\; \omega_3\; \partial \ell / \partial f_3$ | $0.5218$ |
| عبور از $\exp$: $\partial \ell / \partial f_1 = \exp[f_1]\; \omega_2\; \partial \ell / \partial f_2$ | $-0.6868$ |
| عبور از $\sin$: $\partial \ell / \partial f_0 = \cos[f_0]\; \omega_1\; \partial \ell / \partial f_1$ | $-0.1167$ |

**گام ۳ — مشتق پارامترها.** مشتق هر بایاس همان $\partial \ell / \partial f_k$ است و مشتق هر وزن $(\partial \ell / \partial f_k)\, h_k$ (با $h_0 = x$):

| لایه | $k = 0$ | $k = 1$ | $k = 2$ | $k = 3$ |
| --- | --- | --- | --- | --- |
| مشتق بایاس $\partial \ell / \partial \beta_k$ | $-0.1167$ | $-0.6868$ | $0.5218$ | $0.3070$ |
| مشتق وزن $\partial \ell / \partial \omega_k$ | $-0.0934$ | $-0.6768$ | $1.1446$ | $0.1617$ |

برای مثال $\partial \ell / \partial \omega_2 = 0.5218 \times 2.1934 = 1.1446$.

این اعداد را با PyTorch بررسی می‌کنیم. پارامترها را در دو بردار قرار می‌دهیم:

```python
import torch

x, y = torch.tensor(0.8), torch.tensor(1.0)
beta = torch.tensor([1.0, -0.2, 0.3, 0.1], requires_grad=True)
omega = torch.tensor([0.5, 1.0, -0.6, 2.0], requires_grad=True)
```

گذر رو به جلو، دقیقاً مطابق جدول گام ۱:

```python
f0 = beta[0] + omega[0] * x
h1 = torch.sin(f0)
f1 = beta[1] + omega[1] * h1
h2 = torch.exp(f1)
f2 = beta[2] + omega[2] * h2
h3 = torch.cos(f2)
f3 = beta[3] + omega[3] * h3
loss = (f3 - y) ** 2
print(f"loss = {loss.item():.4f}")
```

```
loss = 0.0236
```

و گذر رو به عقب با `backward`:

```python
loss.backward()
print("dl/dbeta  =", beta.grad)
print("dl/domega =", omega.grad)
```

```
dl/dbeta  = tensor([-0.1167, -0.6868,  0.5218,  0.3070])
dl/domega = tensor([-0.0934, -0.6768,  1.1446,  0.1617])
```

هر هشت عدد با جدول گام ۳ یکسان است.

---

### مثال ۲: پیاده‌سازی پس‌انتشار برای یک شبکهٔ عمیق

حالا الگوریتم را برای شبکه‌ای با سه لایهٔ پنهان و ReLU، به شکل برداری، خودمان پیاده می‌کنیم و نتیجه را با PyTorch مقایسه می‌کنیم.

**گام صفر — شبکه و داده.** ابعاد $D_i = 3$، $D_1 = D_2 = D_3 = 4$ و $D_o = 2$ است. پارامترها در دو فهرست `Omega[k]` و `beta[k]` نگه داشته می‌شوند:

```python
import torch
torch.manual_seed(1)

D = [3, 4, 4, 4, 2]          # D_i, D_1, D_2, D_3, D_o
K = 3
Omega = [torch.randn(D[k + 1], D[k], requires_grad=True) for k in range(K + 1)]
beta = [torch.randn(D[k + 1], requires_grad=True) for k in range(K + 1)]
x = torch.randn(D[0])
y = torch.randn(D[-1])
```

**گام ۱ — گذر رو به جلو.** تابع `forward` همهٔ $\mathbf{f}_k$ و $\mathbf{h}_k$ را در دو فهرست ذخیره می‌کند. لایهٔ آخر تابع فعال‌سازی ندارد:

```python
def forward(x):
    h, f = [x], []                                   # h_0 = x
    for k in range(K + 1):
        f.append(beta[k] + Omega[k] @ h[k])          # f_k = beta_k + Omega_k h_k
        if k < K:
            h.append(torch.relu(f[k]))               # h_{k+1} = a[f_k]
    return f, h
```

**گام‌های ۲ و ۳ — گذر رو به عقب.** تابع `backward` سه رابطهٔ الگوریتم را خط به خط پیاده می‌کند. عبارت `(f[k - 1] > 0).float()` همان $\mathbb{I}[\mathbf{f}_{k-1} > 0]$ است، ضرب `*` بین دو بردار همان $\odot$ است و `torch.outer` ضرب بیرونی:

```python
def backward(f, h, y):
    df = [None] * (K + 1)
    df[K] = 2 * (f[K] - y)                           # start: dl/df_K
    for k in range(K, 0, -1):                        # step 2
        df[k - 1] = (f[k - 1] > 0).float() * (Omega[k].T @ df[k])
    dbeta = [df[k] for k in range(K + 1)]            # step 3
    dOmega = [torch.outer(df[k], h[k]) for k in range(K + 1)]
    return dbeta, dOmega
```

پس‌انتشار دستی را اجرا می‌کنیم. دستور `torch.no_grad` را به‌کار می‌بریم تا مطمئن شویم PyTorch هیچ مشتقی برای ما حساب نمی‌کند:

```python
with torch.no_grad():
    f, h = forward(x)
    dbeta, dOmega = backward(f, h, y)
print(f"loss = {((f[K] - y) ** 2).sum().item():.2f}")
print("dl/dOmega_0 =\n", dOmega[0])
```

```
loss = 226.11
dl/dOmega_0 =
 tensor([[   3.8206,    6.3263,   15.8169],
        [ -60.5521, -100.2640, -250.6757],
        [  -1.1509,   -1.9057,   -4.7645],
        [-108.1983, -179.1581, -447.9234]])
```

> [!warning] اعداد بزرگ
> زیان و مشتق‌ها بسیار بزرگ‌اند، چون وزن‌ها را با توزیع نرمال استاندارد (واریانس ۱) مقداردهی کرده‌ایم. در بخش چهارم می‌بینیم که انتخاب درست واریانس اولیه چقدر مهم است.

حالا همین مشتق‌ها را از PyTorch می‌گیریم و برای هر لایه بررسی می‌کنیم که با مشتق‌های دستی برابرند یا نه (تابع `torch.allclose` برابری را با در نظر گرفتن خطای گرد کردن بررسی می‌کند):

```python
f, h = forward(x)
loss = ((f[K] - y) ** 2).sum()
loss.backward()
for k in range(K + 1):
    print(k, torch.allclose(Omega[k].grad, dOmega[k]), torch.allclose(beta[k].grad, dbeta[k]))
```

```
0 True True
1 True True
2 True True
3 True True
```

> [!success] نتیجه
> هر هشت مشتق (چهار ماتریس وزن و چهار بردار بایاس) با پس‌انتشار دستی برابر است. دستور `backward` در PyTorch دقیقاً همین الگوریتم را اجرا می‌کند.

---

### دسته‌ها: جمع گرادیان نمونه‌ها

در SGD زیان یک دسته، مجموع زیان نمونه‌های آن است؛ پس گرادیان آن هم مجموع گرادیان نمونه‌هاست. برای ماتریس وزن یک لایه:

$$
\frac{\partial}{\partial \boldsymbol{\Omega}_k} \sum_{i \in \mathcal{B}} \ell_i = \sum_{i \in \mathcal{B}} \frac{\partial \ell_i}{\partial \mathbf{f}_{k,i}}\, \mathbf{h}_{k,i}^T
$$

که $\mathbf{f}_{k,i}$ و $\mathbf{h}_{k,i}$ مقادیر لایهٔ $k$ برای نمونهٔ $i$ هستند.

> [!tip] شکل ماتریسی
> اگر $\mathbf{h}_{k,i}$ ها را ستون‌های ماتریس $\mathbf{H}_k$ و $\partial \ell_i / \partial \mathbf{f}_{k,i}$ ها را ستون‌های ماتریس $\mathbf{G}_k$ قرار دهیم، این مجموع برابر یک ضرب ماتریسی است: $\mathbf{G}_k \mathbf{H}_k^T$. به همین دلیل پس‌انتشار روی یک دسته با چند ضرب ماتریسی بزرگ انجام می‌شود که روی GPU بسیار سریع است.

این را با شبکهٔ مثال ۲ و یک دستهٔ ۵تایی بررسی می‌کنیم. ابتدا گرادیان را نمونه به نمونه با پس‌انتشار دستی حساب و جمع می‌کنیم:

```python
B = 5
X = torch.randn(B, D[0])                 # B inputs (one per row)
Y = torch.randn(B, D[-1])

total = [torch.zeros_like(W) for W in Omega]
with torch.no_grad():
    for i in range(B):                   # one sample at a time
        f, h = forward(X[i])
        _, dO = backward(f, h, Y[i])
        total = [t + d for t, d in zip(total, dO)]
```

سپس زیان کل دسته را با PyTorch مشتق می‌گیریم و با مجموع بالا مقایسه می‌کنیم:

```python
for W in Omega:
    W.grad = None
loss = sum(((forward(X[i])[0][K] - Y[i]) ** 2).sum() for i in range(B))
loss.backward()
print([torch.allclose(Omega[k].grad, total[k], atol=1e-6) for k in range(K + 1)])
```

```
[True, True, True, True]
```

---

### مشتق‌گیری خودکار و گراف محاسباتی

دستور `backward` چگونه بدون اینکه فرمول شبکه را بداند، این مشتق‌ها را حساب می‌کند؟ PyTorch در طول گذر رو به جلو هر عمل (جمع، ضرب ماتریسی، ReLU و ...) را در یک **گراف محاسباتی** (Computational graph) ثبت می‌کند. هر گره گراف یک عمل ساده است که مشتقش معلوم است. دستور `backward` گراف را **از آخر به اول** پیمایش می‌کند و در هر گره قاعدهٔ زنجیره‌ای را اعمال می‌کند؛ یعنی همان گام ۲ و ۳، ولی برای هر گراف دلخواه. به این روش **مشتق‌گیری خودکار** (Automatic differentiation) می‌گویند.

> [!note] وقتی یک متغیر چند بار استفاده شود
> اگر یک متغیر در چند مسیر به خروجی برسد، مشتق‌های همهٔ مسیرها **جمع** می‌شوند. مثلاً در $z = xy + x$، متغیر $x$ دو بار استفاده شده است: $\partial z / \partial x = y + 1$. این قاعده برای شبکه‌هایی که شاخه دارند (مثلاً وقتی خروجی یک لایه هم به لایهٔ بعد و هم مستقیم به لایه‌های جلوتر می‌رود) مهم است.

برای $x = 2$ و $y = 5$:

```python
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(5.0, requires_grad=True)
z = x * y + x                    # x is used twice
z.backward()
print("z =", z.item(), " dz/dx =", x.grad.item(), " dz/dy =", y.grad.item())
print(type(z.grad_fn).__name__)
```

```
z = 12.0  dz/dx = 6.0  dz/dy = 2.0
AddBackward0
```

مشتق نسبت به $x$ برابر $y + 1 = 6$ است. ویژگی `grad_fn` نشان می‌دهد آخرین عملی که $z$ را ساخته، یک جمع بوده است؛ PyTorch از همین اطلاعات برای پیمایش گراف به عقب استفاده می‌کند.

---

### پیامد: گرادیان‌های محوشونده و انفجاری

اگر گام ۲ را از خروجی تا لایهٔ اول باز کنیم، $\partial \ell / \partial \mathbf{f}_0$ حاصل‌ضرب $K$ ماتریس به شکل $\mathrm{diag}[\mathbf{a}'[\mathbf{f}_{k-1}]]\, \boldsymbol{\Omega}_k^T$ در $\partial \ell / \partial \mathbf{f}_K$ است. در حالت اسکالر، این یعنی حاصل‌ضرب $K$ عدد.

> [!warning] ضرب تعداد زیادی عدد
> اگر هر عامل حدود $0.5$ باشد، پس از ۵۰ لایه گرادیان در $0.5^{50} \approx 9 \times 10^{-16}$ ضرب می‌شود و عملاً **محو** می‌شود؛ اگر هر عامل حدود $1.5$ باشد، در $1.5^{50} \approx 6 \times 10^{8}$ ضرب می‌شود و **منفجر** می‌شود. در هر دو حالت آموزش لایه‌های ابتدایی ممکن نیست. اندازهٔ این عامل‌ها به اندازهٔ وزن‌ها بستگی دارد؛ پس انتخاب مقادیر اولیهٔ وزن‌ها، موضوع بخش چهارم، اهمیت زیادی دارد.

---

### نمونه سؤالات

**سؤال ۱ (محاسباتی).** در یک لایه با ReLU، $\mathbf{f}_{k-1} = [1.5, -0.3, 0.2]^T$ است، $\boldsymbol{\Omega}_k = \begin{bmatrix} 1 & 0 & 2 \\ -1 & 1 & 1 \end{bmatrix}$ و $\partial \ell / \partial \mathbf{f}_k = [2, -1]^T$. مقدار $\partial \ell / \partial \mathbf{f}_{k-1}$ را حساب کنید.

> [!success]- پاسخ
> ابتدا $\boldsymbol{\Omega}_k^T\, \partial \ell / \partial \mathbf{f}_k = [1 \cdot 2 + (-1)(-1), \; 0 \cdot 2 + 1 \cdot (-1), \; 2 \cdot 2 + 1 \cdot (-1)]^T = [3, -1, 3]^T$. سپس ضرب درایه‌به‌درایه در $\mathbb{I}[\mathbf{f}_{k-1} > 0] = [1, 0, 1]^T$: نتیجه $[3, 0, 3]^T$ است.

**سؤال ۲ (محاسباتی).** با داده‌های سؤال ۱ و $\mathbf{h}_k = \text{ReLU}[\mathbf{f}_{k-1}]$، مشتق $\partial \ell / \partial \boldsymbol{\Omega}_k$ را حساب کنید.

> [!success]- پاسخ
> فعال‌سازی‌ها $\mathbf{h}_k = [1.5, 0, 0.2]^T$ هستند و
> $$
> \frac{\partial \ell}{\partial \boldsymbol{\Omega}_k} = \begin{bmatrix} 2 \\ -1 \end{bmatrix} \begin{bmatrix} 1.5 & 0 & 0.2 \end{bmatrix} = \begin{bmatrix} 3 & 0 & 0.4 \\ -1.5 & 0 & -0.2 \end{bmatrix}
> $$
> ستون دوم صفر است، چون واحد دوم خاموش است.

**سؤال ۳ (مفهومی).** اگر به‌جای ReLU از تابع سیگموید $\sigma[z] = 1/(1 + e^{-z})$ استفاده کنیم، رابطهٔ گام ۲ چه تغییری می‌کند؟ بیشترین مقدار $\sigma'$ چقدر است و این برای شبکه‌های عمیق چه پیامدی دارد؟

> [!success]- پاسخ
> فقط $\mathbb{I}[\mathbf{f}_{k-1} > 0]$ با $\sigma'[\mathbf{f}_{k-1}] = \sigma(1 - \sigma)$ جایگزین می‌شود. بیشترین مقدار $\sigma'$ در $z = 0$ برابر $0.25$ است؛ پس در هر لایه گرادیان دست‌کم در عاملی حداکثر $0.25$ ضرب می‌شود (بدون در نظر گرفتن وزن‌ها) و در شبکه‌های عمیق به‌سرعت محو می‌شود. این یکی از دلایل رواج ReLU است.

**سؤال ۴ (محاسباتی).** برای شبکهٔ اسکالر $f = \beta_1 + \omega_1 \tanh[\beta_0 + \omega_0 x]$ با زیان $(f - y)^2$، داده $(x, y) = (1, 0)$ و پارامترهای $\beta_0 = 0$، $\omega_0 = 1$، $\beta_1 = 0$ و $\omega_1 = 2$، مشتق‌های $\partial \ell / \partial \omega_1$ و $\partial \ell / \partial \omega_0$ را (تا دو رقم اعشار) حساب کنید. ($\tanh 1 \approx 0.7616$)

> [!success]- پاسخ
> - گذر رو به جلو: $f_0 = 1$، $h_1 = 0.7616$، $f_1 = 1.5232$.
> - گذر رو به عقب: $\partial \ell / \partial f_1 = 2 \times 1.5232 = 3.0464$؛ با $\tanh' = 1 - \tanh^2 = 0.4200$: $\partial \ell / \partial f_0 = 0.4200 \times 2 \times 3.0464 = 2.559$.
> - پارامترها: $\partial \ell / \partial \omega_1 = 3.0464 \times 0.7616 \approx 2.32$ و $\partial \ell / \partial \omega_0 = 2.559 \times 1 \approx 2.56$.

**سؤال ۵ (درک کد).** در تابع `backward` مثال ۲، اگر خط گام ۲ به‌اشتباه به شکل زیر نوشته شود، چه خطایی رخ می‌دهد؟ اگر ماتریس‌ها مربعی باشند چطور؟

```python
df[k - 1] = (f[k - 1] > 0).float() * (Omega[k] @ df[k])
```

> [!success]- پاسخ
> ماتریس `Omega[k]` ابعاد $D_{k+1} \times D_k$ دارد و `df[k]` بردار $D_{k+1}$ تایی است؛ ضرب بدون ترانهاده فقط وقتی ممکن است که $D_k = D_{k+1}$. در مثال ۲، برای $k = 3$ ماتریس $2 \times 4$ در بردار ۲تایی ضرب می‌شود و PyTorch خطای ناسازگاری ابعاد می‌دهد. اگر ماتریس‌ها مربعی باشند خطایی رخ نمی‌دهد، اما نتیجه **غلط** است؛ چنین خطاهایی خطرناک‌ترند چون دیده نمی‌شوند. مقایسه با `backward` در PyTorch، مانند مثال ۲، راه پیدا کردن آن‌هاست.

**سؤال ۶ (درک کد).** خروجی کد زیر چیست؟

```python
x = torch.tensor(3.0, requires_grad=True)
z = x * x + 2 * x
z.backward()
print(x.grad)
```

> [!success]- پاسخ
> مقدار $x$ در سه جا استفاده شده و مشتق‌های مسیرها جمع می‌شوند: $\partial z / \partial x = 2x + 2 = 8$. خروجی `tensor(8.)` است.
