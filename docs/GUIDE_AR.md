# دليل forge-rl بالعربي

forge-rl فريم ورك لتدريب أجنت ترمينال بالـ Reinforcement Learning على تاسكات انت بتجيبها.
انت بتحط التاسكات في مجلدين بس، والفريم ورك بيعمل الباقي كله.

## الفكرة في سطرين

1. تحط تاسكات التدريب في `tasks/train` وتاسكات الاختبار في `tasks/test` (بفورمات Harbor / Terminal-Bench 2).
2. تكتب `forge run`، والفريم ورك يفحص التاسكات، ويقيس الموديل قبل التدريب، ويدرّبه بـ GRPO، ويقيسه بعد التدريب، ويطلعلك تقرير.

## التسطيب

```bash
pip install "terminal-forge-rl[train,vllm]"
# أو آخر كود من GitHub:
pip install "terminal-forge-rl[train,vllm] @ git+https://github.com/mahmedahmed3355/forge-rl"
```

محتاج: Linux، وPython 3.10 أو أحدث، وDocker، وكارت NVIDIA للمراحل اللي فيها موديل.
`forge validate` لوحده محتاج Docker بس.

## أول تجربة

```bash
forge init my-agent --examples   # مشروع جاهز فيه 3 تاسكات تدريب و2 اختبار
cd my-agent
forge doctor                     # يتأكد من Docker والـ GPU والمكتبات
forge validate                   # يفحص التاسكات
forge run                        # كل حاجة من الأول للآخر
forge report --open              # يفتح التقرير
```

## شكل التاسك

```text
my-task/
├── task.toml            # التايم أوت والموارد والنتورك والتصنيف والصعوبة
├── instruction.md       # المطلوب من الأجنت
├── environment/         # Dockerfile وأي ملفات التاسك محتاجها
├── tests/test.sh        # بيكتب الـ reward في /logs/verifier/reward.txt
└── solution/solve.sh    # الحل المرجعي (الـ oracle)، بيُستخدم في الفحص بس
```

نصيحة مهمة: لو التاسك فيها كذا مطلب، اديله reward جزئي (مثلاً 0.5 لو السكريبت اشتغل، و1 لو النتيجة كمان صح).
الـ reward الجزئي بيدّي GRPO إشارة يتعلم منها، خصوصاً مع الموديلات الصغيرة.

التفاصيل الكاملة في [tasks.md](tasks.md).

## المراحل اللي بيعملها `forge run`

| المرحلة | بتعمل إيه |
|---|---|
| validate | تفحص كل تاسك: الـ image بتتبني، الـ oracle بياخد 1 في كل مرة، عدم عمل أي حاجة بياخد 0، مفيش تسريب للتستات أو الحل، ومفيش تاسك اختبار شبه تاسك تدريب |
| baseline | تقيس الموديل الأساسي على تاسكات الاختبار |
| calibrate | تقيس الموديل على تاسكات التدريب، وتشيل التاسكات اللي بيحلها دايماً (مفيهاش حاجة يتعلمها) |
| warmup | لو الموديل نادراً ما بينجح: SFT على محاولات ناجحة، من موديل أقوى (teacher) أو من محاولات الموديل نفسه |
| train | GRPO متعدد الخطوات بـ TRL: الأجنت بينفذ أوامر في Docker، والتستات بتدي الـ reward |
| evaluate | تقيس كل checkpoint على تاسكات الاختبار، فيطلع منحنى التعلم |
| report | التقرير |

كل مرحلة بتتسجل في `runs/<اسم الرن>/state.json`. لو الرن وقف لأي سبب، `forge resume` بيكمّل من مكانه،
والتدريب بيكمّل من آخر checkpoint.

## التقرير بيقولك إيه

التقرير في `runs/<اسم الرن>/report/report.html`، ملف واحد يفتح من غير نت، وبيجاوب على 3 أسئلة:

- **مستواه دلوقتي إيه؟** pass@1 وpass@k على تاسكات الاختبار، مع فترة ثقة 95%، ومقسمة حسب الكاتيجوري وحسب كل تاسك.
- **اتحسن قد إيه؟** الموديل الأساسي مقابل بعد الـ warm-up مقابل بعد الـ RL، والتاسكات اللي بقى يحلها،
  والتاسكات اللي بقى أسوأ فيها، ومنحنى التعلم.
- **اتعلم إيه؟** الحلقات بتخلص إزاي (خلّص بنفسه / خلصت الخطوات / timeout)، وعدد الأوامر في الحلقة، والبرامج اللي بقى يستخدمها،
  ومثال قبل وبعد على تاسك بقى يحلها، وصحة التدريب، ومحاولات الغش لو حصلت.

## حماية الـ reward

الـ reward هو الإشارة الوحيدة اللي الموديل بيتعلم منها، فالفريم ورك بيحميه على أكتر من مستوى:

- **Security profile** (`sandbox.security`):
  - `standard` (الافتراضي): بيشيل صلاحيات Linux اللي الأجنت مش محتاجها، ويمنع رفع الصلاحيات.
  - `strict`: نفس اللي فوق، وكمان الأجنت بيشتغل كمستخدم عادي مش root، فمش هيقدر يعدّل ملفات النظام ولا الأدوات اللي التستات بتعتمد عليها.
- **عزل التقييم:** قبل ما التستات تشتغل، أي process سابها الأجنت شغالة بتتقفل. أو التاسك تقدر تستخدم الـ separate verifier بتاع Harbor: الملفات المطلوبة بس (`artifacts`) هي اللي بتتنقل لكونتينر جديد، والكونتينر بتاع الأجنت بيتمسح قبل التقييم.
- **سياسة reward واحدة:** نفس القواعد بتتطبق في التدريب وفي التقييم. أي محاولة للعب في ملفات التقييم أو الحل المرجعي بتاخد صفر، وبيتسجل الـ reward الخام والعقوبة والسبب لكل حلقة.

التفاصيل في [SECURITY.md](../SECURITY.md).

## مقارنة التجارب

عشان تتأكد إن التحسن حقيقي ومش صدفة، شغّل نفس الإعدادات بأكتر من seed وقارنهم:

```bash
for s in 1 2 3; do forge run --name seed-$s -s train.seed=$s; done
forge compare seed-1 seed-2 seed-3
```

`forge compare` بيطلعلك متوسط النتيجة والفرق بين الرنات، وبيقولك إيه الإعدادات اللي مختلفة بينهم.
أمثلة تانية للمقارنات في [experiments.md](experiments.md).

## أهم الإعدادات (`forge.yaml`)

```yaml
model:
  name: auto                 # بيختار حجم Qwen3 المناسب للكارت، أو حط اسم أي موديل
warmup:
  enabled: auto
  teacher:                   # اختياري: موديل أقوى عن طريق أي API متوافق مع OpenAI
    base_url: https://openrouter.ai/api/v1
    model: qwen/qwen3-coder
    api_key_env: OPENROUTER_API_KEY
train:
  max_steps: 300
  num_generations: 8
eval:
  attempts: 4
```

تقدر تغيّر أي إعداد من سطر الأوامر: `forge run -s train.max_steps=50`.
كل الإعدادات في [configuration.md](configuration.md).

## على Google Cloud أو AWS

اعمل VM فيها كارت NVIDIA، وبعدين:

```bash
git clone https://github.com/mahmedahmed3355/forge-rl && cd forge-rl
bash scripts/setup_cloud_vm.sh
source .venv/bin/activate
tmux new -s forge
forge run
```

استخدم `tmux` عشان التدريب ميقفش لو الـ SSH فصل. التفاصيل وأنواع المكن في [cloud.md](cloud.md).

## الأوامر

| الأمر | بيعمل إيه |
|---|---|
| `forge init` | يعمل مشروع جديد |
| `forge doctor` | يفحص الجهاز |
| `forge validate` | يفحص التاسكات |
| `forge eval` | يقيس أي موديل (محلي أو adapter أو API) |
| `forge run` | كل حاجة |
| `forge resume` | يكمّل رن وقف |
| `forge status` | حالة الرن والـ reward أثناء التدريب |
| `forge report` | يبني التقرير ويفتحه |
| `forge compare` | يقارن أكتر من رن (seeds أو تجارب مختلفة) |
| `forge export` | يدمج الـ LoRA في الموديل، ويرفعه على Hugging Face لو عايز |
| `forge cleanup` | يمسح الكونتينرات اللي فضلت بعد crash |
