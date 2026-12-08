# فصل ۷: گرادیان‌ها و مقداردهی اولیه (Gradients and Initialization)
## بخش 1-7
---

> [!abstract] طرح کلی فصل
> در فصل ۶ دیدیم که همهٔ الگوریتم‌های برازش (گرادیان کاهشی، SGD، تکانه و Adam) در هر گام به **گرادیان** زیان نسبت به پارامترها، یعنی $\partial L / \partial \boldsymbol{\phi}$، نیاز دارند. تا اینجا این گرادیان را از PyTorch گرفتیم. این فصل در چهار بخش به دو پرسش پاسخ می‌دهد:
> 1. **بخش اول:** ابزار ریاضی لازم، یعنی **مشتق‌گیری برداری و ماتریسی**، را با مثال‌های ساده می‌بینیم.
> 2. **بخش دوم:** این گرادیان برای یک شبکهٔ عمیق چگونه **به‌طور کارآمد** حساب می‌شود؟ الگوریتم **پس‌انتشار** (Backpropagation) را یک بار و به‌طور کامل معرفی می‌کنیم.
> 3. **بخش سوم:** با ابزار بخش اول، گام‌های پس‌انتشار را اثبات می‌کنیم و آن را روی چند مثال اجرا می‌کنیم.
> 4. **بخش چهارم:** پارامترها را پیش از شروع آموزش با چه مقادیری **مقداردهی اولیه** کنیم تا آموزش اصلاً ممکن باشد؟

---
## بخش اول: مشتق‌گیری برداری و ماتریسی (Matrix Calculus)

در یک شبکهٔ عصبی، پارامترها **بردارهای** بایاس و **ماتریس‌های** وزن‌اند و زیان یک **عدد** است. پس برای محاسبهٔ گرادیان باید بتوانیم از یک عدد نسبت به یک بردار یا یک ماتریس مشتق بگیریم و قاعدهٔ زنجیره‌ای را برای بردارها بنویسیم. در فصل ۶ گرادیان را همیشه مؤلفه‌به‌مؤلفه حساب کردیم؛ در این بخش شکل برداری و ماتریسی همان محاسبات را می‌بینیم. ایدهٔ اصلی ساده است: **هر مشتق برداری یا ماتریسی، فقط جدولی منظم از مشتق‌های جزئی معمولی است.**

> [!info] چهار حالت
> بسته به اینکه ورودی و خروجی تابع عدد، بردار یا ماتریس باشند، چهار حالت داریم که در این بخش به ترتیب می‌بینیم:
> 1. مشتق یک **عدد** نسبت به یک **بردار** (گرادیان)؛
> 2. مشتق یک **بردار** نسبت به یک **بردار** (ژاکوبی)؛
> 3. قاعدهٔ زنجیره‌ای برای بردارها؛
> 4. مشتق یک **عدد** نسبت به یک **ماتریس**.

---

### مشتق یک عدد نسبت به یک بردار (گرادیان)

فرض کنید $f$ تابعی باشد که یک بردار $\mathbf{x} = [x_1, x_2, \dots, x_D]^T$ را می‌گیرد و یک **عدد** برمی‌گرداند (مثل زیان). مشتق $f$ نسبت به $\mathbf{x}$ برداری **هم‌اندازهٔ** $\mathbf{x}$ است که درایهٔ $i$-ام آن مشتق جزئی $f$ نسبت به $x_i$ است:

$$
\frac{\partial f}{\partial \mathbf{x}} =
\begin{bmatrix}
\dfrac{\partial f}{\partial x_1} \\[6pt]
\dfrac{\partial f}{\partial x_2} \\
\vdots \\
\dfrac{\partial f}{\partial x_D}
\end{bmatrix}
$$

این همان **گرادیان** است که در فصل ۶ در گرادیان کاهشی استفاده کردیم. درایهٔ $i$-ام می‌گوید اگر فقط $x_i$ را کمی تغییر دهیم، $f$ چقدر تغییر می‌کند.

> [!example] مثال ۱: تابع خطی
> فرض کنید $\mathbf{a} = [2, -1, 3]^T$ و $f = \mathbf{a}^T \mathbf{x} = 2x_1 - x_2 + 3x_3$.
> مشتق‌های جزئی برابرند با $\partial f / \partial x_1 = 2$، $\partial f / \partial x_2 = -1$ و $\partial f / \partial x_3 = 3$. پس
> $$
> \frac{\partial\, (\mathbf{a}^T \mathbf{x})}{\partial \mathbf{x}} = \mathbf{a}
> $$
> درست مانند حالت اسکالر که مشتق $ax$ برابر $a$ است.

> [!example] مثال ۲: مجموع مربعات
> برای $f = \mathbf{x}^T \mathbf{x} = x_1^2 + x_2^2 + x_3^2$، مشتق جزئی نسبت به $x_i$ برابر $2x_i$ است؛ پس
> $$
> \frac{\partial\, (\mathbf{x}^T \mathbf{x})}{\partial \mathbf{x}} = 2\mathbf{x}
> $$
> مانند حالت اسکالر که مشتق $x^2$ برابر $2x$ است. برای $\mathbf{x} = [1, 4, -2]^T$ گرادیان برابر $[2, 8, -4]^T$ است.

> [!example] مثال ۳: زیان کمترین مربعات
> زیان کمترین مربعات برای خروجی برداری $\mathbf{f}$ و هدف $\mathbf{y}$ برابر $$\ell = \sum_m (f_m - y_m)^2$$ است. مشتق جزئی نسبت به $f_m$ برابر $2(f_m - y_m)$ است؛ پس
> $$
> \frac{\partial \ell}{\partial \mathbf{f}} = 2(\mathbf{f} - \mathbf{y})
> $$
> در بخش دوم خواهیم دید که این بردار نقطهٔ شروع الگوریتم پس‌انتشار است. برای $\mathbf{f} = [1.5, -0.5]^T$ و $\mathbf{y} = [1, 0.5]^T$: زیان $\ell = 0.25 + 1 = 1.25$ و گرادیان $[1, -2]^T$.

این سه مثال را با PyTorch بررسی می‌کنیم. ابتدا مثال ۱ و ۲:

```python
import torch

a = torch.tensor([2.0, -1.0, 3.0])
x = torch.tensor([1.0, 4.0, -2.0], requires_grad=True)

f = a @ x                        # a^T x
f.backward()
print("d(a^T x)/dx =", x.grad)

x.grad = None                    # clear the stored gradient
f = x @ x                        # x^T x
f.backward()
print("d(x^T x)/dx =", x.grad)
```

```
d(a^T x)/dx = tensor([ 2., -1.,  3.])
d(x^T x)/dx = tensor([ 2.,  8., -4.])
```

و مثال ۳:

```python
f = torch.tensor([1.5, -0.5], requires_grad=True)
y = torch.tensor([1.0, 0.5])
loss = ((f - y) ** 2).sum()
loss.backward()
print("loss =", loss.item(), "  dl/df =", f.grad)
```

```
loss = 1.25   dl/df = tensor([ 1., -2.])
```

---

### مشتق یک بردار نسبت به یک بردار (ژاکوبی)

حالا فرض کنید تابع، یک بردار $\mathbf{x}$ با $D$ درایه را بگیرد و یک **بردار** $\mathbf{y}$ با $M$ درایه برگرداند. هر درایهٔ خروجی را می‌توان نسبت به هر درایهٔ ورودی مشتق گرفت؛ پس $D \times M$ مشتق جزئی داریم که در یک ماتریس به نام **ژاکوبی** (Jacobian) مرتب می‌شوند:

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} =
\begin{bmatrix}
\dfrac{\partial y_1}{\partial x_1} & \dfrac{\partial y_2}{\partial x_1} & \cdots & \dfrac{\partial y_M}{\partial x_1} \\[8pt]
\vdots & \vdots & \ddots & \vdots \\[4pt]
\dfrac{\partial y_1}{\partial x_D} & \dfrac{\partial y_2}{\partial x_D} & \cdots & \dfrac{\partial y_M}{\partial x_D}
\end{bmatrix}
$$

> [!note] قرارداد ابعاد
> در این جزوه، ماتریس $\partial \mathbf{y} / \partial \mathbf{x}$ ابعاد $\dim(\mathbf{x}) \times \dim(\mathbf{y})$ دارد: **سطر $i$ به ورودی $x_i$** و **ستون $j$ به خروجی $y_j$** مربوط است. با این قرارداد، گرادیانِ بالا حالت خاص $M = 1$ است (یک ستون)، و همان‌طور که خواهیم دید، قاعدهٔ زنجیره‌ای به ترتیب طبیعی «از ورودی به خروجی» نوشته می‌شود. بعضی منابع قرارداد ترانهاده را به کار می‌برند؛ پس هنگام خواندن منابع دیگر به ابعاد دقت کنید.

> [!example] مثال ۴: تابع خطی برداری
> فرض کنید $\mathbf{y} = \mathbf{A}\mathbf{x}$ با
> $$
> \mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ -1 & 0 & 3 \end{bmatrix}
> \quad\Longrightarrow\quad
> y_1 = x_1 + 2x_2, \qquad y_2 = -x_1 + 3x_3
> $$
> ستون اول ژاکوبی مشتق‌های $y_1$ نسبت به $x_1, x_2, x_3$ است: $[1, 2, 0]^T$؛ ستون دوم مشتق‌های $y_2$: $[-1, 0, 3]^T$. پس
> $$
> \frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \begin{bmatrix} 1 & -1 \\ 2 & 0 \\ 0 & 3 \end{bmatrix} = \mathbf{A}^T
> $$
> در حالت کلی: $\partial (\mathbf{A}\mathbf{x}) / \partial \mathbf{x} = \mathbf{A}^T$. اگر بایاس هم اضافه شود، $\mathbf{y} = \mathbf{b} + \mathbf{A}\mathbf{x}$، ژاکوبی تغییری نمی‌کند، چون $\mathbf{b}$ به $\mathbf{x}$ وابسته نیست.

> [!example] مثال ۵: تابع درایه‌به‌درایه (مثل ReLU)
> اگر $\mathbf{h} = \mathbf{a}[\mathbf{f}]$ تابع $a$ را روی هر درایه جداگانه اعمال کند، $h_j$ فقط به $f_j$ وابسته است؛ پس $\partial h_j / \partial f_i = 0$ برای $i \neq j$ و ژاکوبی **قطری** است:
> $$
> \frac{\partial \mathbf{h}}{\partial \mathbf{f}} = \mathrm{diag}\big[a'[f_1], \dots, a'[f_D]\big]
> $$
> برای ReLU، $a'[f] = 1$ اگر $f > 0$ و در غیر این صورت ۰. مثلاً برای $\mathbf{f} = [2, -1, 0.5]^T$:
> $$
> \frac{\partial \mathbf{h}}{\partial \mathbf{f}} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}
> $$
> ضرب یک بردار در این ماتریس قطری همان ضرب درایه‌به‌درایه در $\mathbb{I}[\mathbf{f} > 0] = [1, 0, 1]^T$ است؛ تابع نشانگر $\mathbb{I}[\mathbf{f} > 0]$ برداری است که درایه‌هایش برای $f_m > 0$ برابر ۱ و در غیر این صورت ۰ است، یعنی همان **مشتق ReLU**.
>
> ضرب **درایه‌به‌درایه** (Element-wise product) دو بردار را با $\odot$ نشان می‌دهیم؛ مثلاً $[1, 0, 1]^T \odot [5, 3, -2]^T = [5, 0, -2]^T$. پس برای ReLU و هر بردار $\mathbf{u}$:
> $$
> \frac{\partial \mathbf{h}}{\partial \mathbf{f}}\, \mathbf{u} = \mathbb{I}[\mathbf{f} > 0] \odot \mathbf{u}
> $$

در PyTorch، تابع `torch.autograd.functional.jacobian` ژاکوبی را حساب می‌کند. دقت کنید که PyTorch از قرارداد **ترانهاده** استفاده می‌کند: خروجی آن ابعاد $\dim(\mathbf{y}) \times \dim(\mathbf{x})$ دارد. برای مثال ۴:

```python
from torch.autograd.functional import jacobian

A = torch.tensor([[1.0, 2.0, 0.0],
                  [-1.0, 0.0, 3.0]])
x = torch.tensor([1.0, 1.0, 1.0])

J = jacobian(lambda v: A @ v, x)     # PyTorch layout: dim(y) x dim(x)
print(J)
print("our dy/dx = J.T:\n", J.T)
```

```
tensor([[ 1.,  2.,  0.],
        [-1.,  0.,  3.]])
our dy/dx = J.T:
 tensor([[ 1., -1.],
        [ 2.,  0.],
        [ 0.,  3.]])
```

و برای ReLU در مثال ۵:

```python
f = torch.tensor([2.0, -1.0, 0.5])
print(jacobian(torch.relu, f))
```

```
tensor([[1., 0., 0.],
        [0., 0., 0.],
        [0., 0., 1.]])
```

ژاکوبی ReLU قطری و متقارن است، پس در هر دو قرارداد یکسان است.

---

### قاعدهٔ زنجیره‌ای برای بردارها

در حالت اسکالر، اگر $z = g[y]$ و $y = f[x]$، آنگاه $\dfrac{dz}{dx} = \dfrac{dy}{dx}\,\dfrac{dz}{dy}$. در حالت برداری **همین رابطه** با ژاکوبی‌ها برقرار است: اگر $\mathbf{y}$ تابعی از $\mathbf{x}$ و $\mathbf{z}$ تابعی از $\mathbf{y}$ باشد،

$$
\frac{\partial \mathbf{z}}{\partial \mathbf{x}} = \frac{\partial \mathbf{y}}{\partial \mathbf{x}}\, \frac{\partial \mathbf{z}}{\partial \mathbf{y}}
$$

ابعاد با هم جور است: ماتریس $\dim(\mathbf{x}) \times \dim(\mathbf{y})$ ضربدر ماتریس $\dim(\mathbf{y}) \times \dim(\mathbf{z})$ می‌دهد $\dim(\mathbf{x}) \times \dim(\mathbf{z})$. برای زنجیرهٔ طولانی‌تر هم ژاکوبی‌ها به همان ترتیب «از ورودی به خروجی» در هم ضرب می‌شوند. وقتی خروجی نهایی یک عدد باشد (مثل زیان)، آخرین عامل یک بردار است و حاصل هم یک بردار (گرادیان).

> [!example] مثال ۶: زیان یک تابع خطی
> زیان $\ell = \|\mathbf{A}\mathbf{x} - \mathbf{t}\|^2$ را با همان ماتریس $\mathbf{A}$ مثال ۴، $\mathbf{x} = [1, 1, 1]^T$ و $\mathbf{t} = [2, 1]^T$ در نظر بگیرید. آن را دو مرحله‌ای می‌نویسیم: $$\mathbf{y} = \mathbf{A}\mathbf{x}$$ و 
> $$\ell = \|\mathbf{y} - \mathbf{t}\|^2= (\mathbf{y} - \mathbf{t})^\top(\mathbf{y} - \mathbf{t})$$.
>
> **قاعدهٔ زنجیره‌ای در حالت کلی:** $\partial \ell / \partial \mathbf{x} = (\partial \mathbf{y} / \partial \mathbf{x})\, (\partial \ell / \partial \mathbf{y})$.
>
> **جایگذاری** با مثال‌های ۳ و ۴: $\partial \mathbf{y} / \partial \mathbf{x} = \mathbf{A}^T$ و $\partial \ell / \partial \mathbf{y} = 2(\mathbf{y} - \mathbf{t})$؛ پس
> $$
> \frac{\partial \ell}{\partial \mathbf{x}} = 2\mathbf{A}^T(\mathbf{A}\mathbf{x} - \mathbf{t})
> $$
> **اعداد:** $\mathbf{y} = [3, 2]^T$، پس $\ell = 1 + 1 = 2$ و $\partial \ell / \partial \mathbf{y} = [2, 2]^T$. در نتیجه
> $$
> \frac{\partial \ell}{\partial \mathbf{x}} = \begin{bmatrix} 1 & -1 \\ 2 & 0 \\ 0 & 3 \end{bmatrix} \begin{bmatrix} 2 \\ 2 \end{bmatrix} = \begin{bmatrix} 0 \\ 4 \\ 6 \end{bmatrix}
> $$
> اگر هر سطر $\mathbf{A}$ ورودی یک نمونه، $\mathbf{t}$ بردار خروجی‌ها و $\mathbf{x}$ بردار پارامترها باشد، این همان گرادیان رگرسیون خطی فصل ۶ است که آنجا مؤلفه‌به‌مؤلفه نوشتیم.

```python
x = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
t = torch.tensor([2.0, 1.0])
loss = ((A @ x - t) ** 2).sum()
loss.backward()
print("loss =", loss.item(), "  dl/dx =", x.grad)
```

```
loss = 2.0   dl/dx = tensor([0., 4., 6.])
```

> [!tip] پیوند با پس‌انتشار
> مثال ۶ الگوی کلی بخش بعد را نشان می‌دهد: وقتی مشتق زیان از یک لایهٔ خطی به عقب برمی‌گردد، در **ترانهادهٔ** ماتریس آن (اینجا $\mathbf{A}^T$) ضرب می‌شود؛ و عبور از ReLU (مثال ۵) یعنی ضرب درایه‌به‌درایه در $\mathbb{I}[\mathbf{f} > 0]$. در بخش دوم همین دو قاعده، لایه به لایه، الگوریتم پس‌انتشار را می‌سازند.

---

### مشتق یک عدد نسبت به یک ماتریس

آخرین حالت، مشتق یک عدد (مثل زیان) نسبت به یک **ماتریس** (مثل ماتریس وزن یک لایه) است. تعریف مانند گرادیان است: ماتریسی **هم‌اندازهٔ** $\boldsymbol{\Omega}$ که درایهٔ $(m, n)$ آن $\partial \ell / \partial \omega_{mn}$ است.

مهم‌ترین مورد برای ما یک **لایهٔ خطی** $\mathbf{f} = \boldsymbol{\beta} + \boldsymbol{\Omega}\mathbf{h}$ با ورودی $\mathbf{h}$، ماتریس وزن $\boldsymbol{\Omega}$ و بردار بایاس $\boldsymbol{\beta}$ است (ساختمان اصلی شبکه‌ای که در بخش دوم می‌بینیم)، وقتی $\partial \ell / \partial \mathbf{f}$ را از قبل داریم. درایهٔ $m$-ام خروجی برابر است با

$$
f_m = \beta_m + \sum_{n} \omega_{mn} h_n
$$

پس وزن $\omega_{mn}$ فقط در $f_m$ ظاهر می‌شود و $\partial f_m / \partial \omega_{mn} = h_n$. با قاعدهٔ زنجیره‌ای:

$$
\frac{\partial \ell}{\partial \omega_{mn}} = \frac{\partial f_m}{\partial \omega_{mn}}\,\frac{\partial \ell}{\partial f_m} = \frac{\partial \ell}{\partial f_m}\, h_n
$$

درایهٔ $(m, n)$ برابر «درایهٔ $m$-ام $\partial \ell / \partial \mathbf{f}$» ضربدر «درایهٔ $n$-ام $\mathbf{h}$» است؛ این دقیقاً تعریف **ضرب بیرونی** (Outer product) است: برای دو بردار $\mathbf{u}$ و $\mathbf{h}$، حاصل $\mathbf{u}\,\mathbf{h}^T$ ماتریسی است که درایهٔ $(m, n)$ آن $u_m h_n$ است. پس

$$
\frac{\partial \ell}{\partial \boldsymbol{\Omega}} = \frac{\partial \ell}{\partial \mathbf{f}}\, \mathbf{h}^T,
\qquad
\frac{\partial \ell}{\partial \boldsymbol{\beta}} = \frac{\partial \ell}{\partial \mathbf{f}}
$$

رابطهٔ دوم از اینجا می‌آید که $\partial f_m / \partial \beta_m = 1$.

> [!example] مثال ۷: مشتق نسبت به ماتریس وزن
> فرض کنید $\boldsymbol{\Omega}$ ماتریسی $2 \times 3$ باشد، $\mathbf{h} = [1, 2, -1]^T$ و بدانیم $\partial \ell / \partial \mathbf{f} = [1, -2]^T$. آنگاه
> $$
> \frac{\partial \ell}{\partial \boldsymbol{\Omega}} = \begin{bmatrix} 1 \\ -2 \end{bmatrix} \begin{bmatrix} 1 & 2 & -1 \end{bmatrix} = \begin{bmatrix} 1 & 2 & -1 \\ -2 & -4 & 2 \end{bmatrix}
> $$
> که دقیقاً ابعاد $\boldsymbol{\Omega}$ را دارد. برای مثال، درایهٔ $(2, 3)$ برابر $(-2) \times (-1) = 2$ است.

برای بررسی با PyTorch به زیانی نیاز داریم که مشتقش نسبت به $\mathbf{f}$ دقیقاً $[1, -2]^T$ باشد؛ تابع خطی $\ell = \mathbf{g}^T \mathbf{f}$ با $\mathbf{g} = [1, -2]^T$ (طبق مثال ۱) همین ویژگی را دارد. مقدار اولیهٔ $\boldsymbol{\Omega}$ و $\boldsymbol{\beta}$ اهمیتی ندارد:

```python
torch.manual_seed(0)
Omega = torch.randn(2, 3, requires_grad=True)
beta = torch.randn(2, requires_grad=True)
h = torch.tensor([1.0, 2.0, -1.0])
g = torch.tensor([1.0, -2.0])          # plays the role of dl/df

f = beta + Omega @ h
loss = g @ f                           # so that dl/df = g
loss.backward()
print("dl/dOmega =\n", Omega.grad)
print("dl/dbeta  =", beta.grad)
```

```
dl/dOmega =
 tensor([[ 1.,  2., -1.],
        [-2., -4.,  2.]])
dl/dbeta  = tensor([ 1., -2.])
```

---

### جدول خلاصهٔ قواعد

| رابطه | مشتق | ابعاد مشتق |
| --- | --- | --- |
| تابع خطی $\mathbf{a}^T \mathbf{x}$ | بردار $\mathbf{a}$ | هم‌اندازهٔ $\mathbf{x}$ |
| مجموع مربعات $\mathbf{x}^T \mathbf{x}$ | بردار $2\mathbf{x}$ | هم‌اندازهٔ $\mathbf{x}$ |
| زیان $\lVert \mathbf{f} - \mathbf{y} \rVert^2$ نسبت به $\mathbf{f}$ | بردار $2(\mathbf{f} - \mathbf{y})$ | هم‌اندازهٔ $\mathbf{f}$ |
| تبدیل خطی $\mathbf{b} + \mathbf{A}\mathbf{x}$ نسبت به $\mathbf{x}$ | ماتریس $\mathbf{A}^T$ | $\dim(\mathbf{x}) \times \dim(\mathbf{y})$ |
| تابع درایه‌به‌درایه $\mathbf{a}[\mathbf{f}]$ | ماتریس $\mathrm{diag}\big[\mathbf{a}'[\mathbf{f}]\big]$ | مربعی |
| زنجیره $\mathbf{x} \rightarrow \mathbf{y} \rightarrow \mathbf{z}$ | حاصل‌ضرب $(\partial \mathbf{y}/\partial \mathbf{x})(\partial \mathbf{z}/\partial \mathbf{y})$ | $\dim(\mathbf{x}) \times \dim(\mathbf{z})$ |
| زیان نسبت به $\boldsymbol{\Omega}$ در $\mathbf{f} = \boldsymbol{\beta} + \boldsymbol{\Omega}\mathbf{h}$ | ضرب بیرونی $(\partial \ell / \partial \mathbf{f})\, \mathbf{h}^T$ | هم‌اندازهٔ $\boldsymbol{\Omega}$ |

> [!success] نتیجه
> این چند قاعده تمام ابزاری است که برای پس‌انتشار لازم داریم. در بخش دوم الگوریتم پس‌انتشار را با همین قواعد می‌نویسیم و در بخش سوم درستی آن را اثبات می‌کنیم.

---

### نمونه سؤالات

**سؤال ۱ (محاسباتی).** گرادیان تابع $f = \mathbf{a}^T \mathbf{x} + \mathbf{x}^T \mathbf{x}$ را برای $\mathbf{a} = [1, 0, -2]^T$ در نقطهٔ $\mathbf{x} = [3, -1, 1]^T$ حساب کنید.

> [!success]- پاسخ
> با جمع دو قاعده: $\partial f / \partial \mathbf{x} = \mathbf{a} + 2\mathbf{x} = [1 + 6, \; 0 - 2, \; -2 + 2]^T = [7, -2, 0]^T$.

**سؤال ۲ (محاسباتی).** تابع $\mathbf{y} = [x_1 x_2, \; x_1 + x_3]^T$ داده شده است. ژاکوبی $\partial \mathbf{y} / \partial \mathbf{x}$ را (با قرارداد این جزوه) در نقطهٔ $\mathbf{x} = [2, 3, -1]^T$ بنویسید.

> [!success]- پاسخ
> ستون اول، مشتق‌های $y_1 = x_1 x_2$ است: $[x_2, x_1, 0]^T = [3, 2, 0]^T$. ستون دوم، مشتق‌های $y_2 = x_1 + x_3$: $[1, 0, 1]^T$. پس
> $$
> \frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \begin{bmatrix} 3 & 1 \\ 2 & 0 \\ 0 & 1 \end{bmatrix}
> $$

**سؤال ۳ (مفهومی).** فرض کنید $\mathbf{x}$ پنج درایه دارد، $\mathbf{y} = \mathbf{A}\mathbf{x}$ با $\mathbf{A}$ به ابعاد $4 \times 5$ و $\ell$ یک عدد است که به $\mathbf{y}$ وابسته است. ابعاد $\partial \mathbf{y} / \partial \mathbf{x}$، $\partial \ell / \partial \mathbf{y}$ و $\partial \ell / \partial \mathbf{x}$ را بنویسید و نشان دهید ضرب ماتریسی قاعدهٔ زنجیره‌ای از نظر ابعاد درست است.

> [!success]- پاسخ
> ماتریس $\partial \mathbf{y} / \partial \mathbf{x} = \mathbf{A}^T$ ابعاد $5 \times 4$ دارد، بردار $\partial \ell / \partial \mathbf{y}$ چهار درایه و بردار $\partial \ell / \partial \mathbf{x}$ پنج درایه. حاصل‌ضرب $(5 \times 4)(4 \times 1)$ برداری $5 \times 1$ است که با ابعاد $\mathbf{x}$ جور است.

**سؤال ۴ (محاسباتی).** در یک لایهٔ خطی $\mathbf{f} = \boldsymbol{\beta} + \boldsymbol{\Omega}\mathbf{h}$، ورودی $\mathbf{h} = [1, 0, 3]^T$ است و می‌دانیم $\partial \ell / \partial \mathbf{f} = [2, -1]^T$. مشتق‌های $\partial \ell / \partial \boldsymbol{\Omega}$ و $\partial \ell / \partial \boldsymbol{\beta}$ را حساب کنید. چرا ستون دوم $\partial \ell / \partial \boldsymbol{\Omega}$ صفر است؟

> [!success]- پاسخ
> $$
> \frac{\partial \ell}{\partial \boldsymbol{\Omega}} = \begin{bmatrix} 2 \\ -1 \end{bmatrix} \begin{bmatrix} 1 & 0 & 3 \end{bmatrix} = \begin{bmatrix} 2 & 0 & 6 \\ -1 & 0 & -3 \end{bmatrix},
> \qquad
> \frac{\partial \ell}{\partial \boldsymbol{\beta}} = \begin{bmatrix} 2 \\ -1 \end{bmatrix}
> $$
> ستون دوم به وزن‌هایی مربوط است که در $h_2$ ضرب می‌شوند. چون $h_2 = 0$، تغییر این وزن‌ها اثری روی $\mathbf{f}$ و در نتیجه روی زیان ندارد.

**سؤال ۵ (محاسباتی).** برای $\mathbf{h} = \text{ReLU}[\mathbf{z}]$ با $\mathbf{z} = [-1, 2]^T$ می‌دانیم $\partial \ell / \partial \mathbf{h} = [5, 3]^T$. مقدار $\partial \ell / \partial \mathbf{z}$ چقدر است؟

> [!success]- پاسخ
> ژاکوبی ReLU برابر $\mathrm{diag}[0, 1]$ است؛ پس $\partial \ell / \partial \mathbf{z} = [0 \times 5, \; 1 \times 3]^T = [0, 3]^T$. مشتق از واحد غیرفعال ($z_1 < 0$) عبور نمی‌کند.

**سؤال ۶ (درک کد).** در کد زیر، `J` چه ابعادی دارد و چه رابطه‌ای با $\partial \mathbf{y} / \partial \mathbf{x}$ در قرارداد این جزوه دارد؟ اگر خط `x.grad = None` در مثال‌های ۱ و ۲ حذف شود، خروجی دوم چه می‌شود؟

```python
A = torch.randn(4, 5)
J = jacobian(lambda v: A @ v, torch.randn(5))
```

> [!success]- پاسخ
> ماتریس `J` ابعاد $4 \times 5$ دارد و برابر خود $\mathbf{A}$ است؛ PyTorch ژاکوبی را با ابعاد $\dim(\mathbf{y}) \times \dim(\mathbf{x})$ برمی‌گرداند، پس $\partial \mathbf{y} / \partial \mathbf{x}$ در قرارداد این جزوه برابر `J.T` است. بدون `x.grad = None`، گرادیان دوم به گرادیان قبلی **اضافه** می‌شود و خروجی دوم $[2, -1, 3] + [2, 8, -4] = [4, 7, -1]$ می‌شود.
