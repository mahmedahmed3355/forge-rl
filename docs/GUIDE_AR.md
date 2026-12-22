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

## مفيش عندك GPU؟

### Kaggle (ببلاش)

Kaggle بيدّيك GPU ببلاش، بس مينفعش تشغّل عليه Docker. الحل إن التدريب يشتغل على الـ GPU بتاع Kaggle، والـ containers تشتغل على جهازك انت. الاتنين بيتكلموا عن طريق SSH جوه شبكة Tailscale خاصة، فمفيش حاجة بتتفتح على النت.

1. على جهازك:
   ```bash
   git clone https://github.com/mahmedahmed3355/forge-rl && cd forge-rl
   ssh-keygen -t ed25519 -N "" -f ~/forge_kaggle
   bash scripts/remote_docker/host_setup.sh "$(cat ~/forge_kaggle.pub)"
   ```
   السكريبت ده بيسطّب Docker وSSH وTailscale لو مش موجودين، وفي الآخر بيطبعلك القيمتين اللي هتحتاجهم في الـ notebook.
2. من لوحة تحكم Tailscale، اعمل auth key، وعلّم على Reusable وEphemeral.
3. ارفع `scripts/kaggle/forge_rl_kaggle.ipynb` على Kaggle، وشغّل GPU T4 والإنترنت من الإعدادات.
4. ضيف الـ secrets دي: `TS_AUTHKEY` و`FORGE_SSH_KEY` و`FORGE_DOCKER_HOST_ADDR` و`FORGE_DOCKER_USER`.
5. شغّل الخلايا بالترتيب. وخلي جهازك صاحي وعلى النت طول ما التدريب شغال.

التفاصيل في [kaggle.md](kaggle.md).

### Google Cloud بالـ $300

```bash
bash scripts/gcp/forge_gcp.sh quota     # تشوف عندك quota للـ GPU ولا لأ
bash scripts/gcp/forge_gcp.sh create    # VM فيها L4 واحد
bash scripts/gcp/forge_gcp.sh setup     # يسطّب Docker وforge-rl
bash scripts/gcp/forge_gcp.sh ssh
bash scripts/gcp/forge_gcp.sh stop      # بعد ما تخلص، عشان ما تدفعش على الـ GPU وهو مش شغال
```

خلي بالك: حساب الـ Free Trial مينفعش يضيف GPU. لازم ترقّيه لـ Paid الأول، والرصيد اللي فاضل مش بيضيع. وبعدها تطلب quota للـ GPU. التفاصيل في [cloud.md](cloud.md).

## مخزن التراجكتوري (Trajectory Store)

كل محاولة الأجنت بيعملها بتتحفظ في مخزن واحد للمشروع كله (`.forge/trajectories`): التقييم، والـ calibration، والـ teacher، وكل rollout في الـ GRPO. ومع كل محاولة بيتحفظ:
- المحادثة كاملة.
- تفاصيل الـ reward.
- إصدار التاسك (hash)، عشان لو التاسك اتعدلت المحاولات القديمة بتاعتها تتعلّم إنها قديمة.
- في الـ GRPO كمان: الـ token ids والـ tool mask والـ logprobs.

```bash
forge traj stats                              # كام محاولة وكام نجاح لكل تاسك
forge traj ls --task fix-script --failed      # المحاولات الفاشلة لتاسك معينة
forge traj show 3fa2c9                        # محاولة واحدة بالتفصيل
forge traj export rft.jsonl --format sft      # المحاولات الناجحة للتدريب
forge traj export prefs.jsonl --format pairs  # أزواج ناجح/فاشل لـ DPO
```

الـ export بيطلّع بيانات تدريب نضيفة بس: تاسكات الترين، والإصدار الحالي من كل تاسك، من غير محاولات فيها غش، ومن غير تكرار.
المرحلة الجاية إن الفريم ورك يتعلم من المخزن ده بنفسه. التفاصيل في [replay.md](replay.md).

## انت بتجيب إيه وبتاخد إيه

الأجنت هنا = **موديل** (الأوزان اللي بتتعلم) جوه **سكافولد** (التعليمات والأدوات وعدد الخطوات).

| بتجيب | إزاي | لازم؟ |
|---|---|---|
| **التاسكات** بصيغة Harbor في `tasks/train` و`tasks/test` | فولدرات | أيوه، ودي الحاجة الوحيدة اللي محدش يعملها بدالك |
| **موديل أوزانه مفتوحة**: اسم على Hugging Face أو فولدر فيه الأوزان كاملة | `model.name` | لأ، `auto` بيختار Qwen3 على حسب الـ GPU |
| **LoRA adapter** دربته قبل كده وعايز تكمّل عليه | `model.adapter` (فولدر أو repo على HF) | لأ |
| **السكافولد بتاعك** (تعليمات وأدوات) | `agent.type: module:Class` | لأ، فيه أجنت جاهز |
| **موديل teacher** على أي API متوافق مع OpenAI | `warmup.teacher` | لأ |

وبتاخد: **LoRA adapter** متدرّب على تاسكاتك (وبـ `forge export` موديل كامل مدموج تقدر ترفعه على Hugging Face)،
والتقرير (قبل وبعد)، وكل المحاولات في مخزن التراجكتوري.

* لو حطيت `model.adapter`، بيتدمج في الموديل مرة واحدة في أول الرن، والـ baseline بيقيس موديلك انت (الأساسي + اللورا)،
  والتدريب بيكمّل من هناك. ولو `model.name: auto` بياخد اسم الموديل الأساسي من `adapter_config.json`.
* موديلات الـ API بس (GPT، Claude، Gemini) مالهاش أوزان فمش بتتدرّب؛ بتنفع teacher أو تقيّمها بـ `forge eval --endpoint`.

## قبل التدريب: هل التيستات بتاعتك قوية؟

الـ RL بيحسّن الـ reward مش النية اللي وراه. لو ملف فاضي بينجح في التيستات، الموديل هيتعلم يكتب ملفات فاضية.
`forge audit` بيجرّب حلول غلط متعمدة على كل تاسك (ملفات فاضية، كلام عشوائي، مسح فولدر الشغل، reward مزروع)
ويقولك كل تاسك: robust أو partial أو weak. صلّح التاسكات الـ weak قبل ما تدرّب عليها.

## المحاولات الطويلة

`agent.context` بيخلي المحاولات الطويلة جوه حدود السياق: السطور المتكررة بتتلم، و`output_budget_chars` بيقلل
المخرجات بعد ما المحاولة تاخد كمية معينة (نفس الكلام في التقييم والتدريب)، و`compaction: elide` بيختصر مخرجات
الأوامر القديمة لما السياق يقرب يتملي (في التقييم وجمع البيانات). وقسم "Why attempts failed" في التقرير بيقولك
المحاولات بتفشل ليه.

## هات الأجنت بتاعك

الموديل بيتدرّب جوه **أجنت**: التعليمات، شكل التاسك، الأدوات، وعدد الخطوات. الأجنت الجاهز هو الافتراضي،
وبتاعك عبارة عن class صغيرة في بايثون، ونفس الأجنت ده هو اللي بيتعمل بيه التقييم والـ warm-up والتدريب.

```python
# plugins.py جنب forge.yaml
import shlex
from forge_rl.agents import Agent, sandbox_tool, host_tool

@sandbox_tool                      # بتشتغل جوه كونتينر التاسك
def search_code(pattern: str, path: str = ".") -> str:
    """Search files for a regular expression.

    Args:
        pattern: Extended regular expression.
        path: Where to search.
    """
    return f"grep -rnE -- {shlex.quote(pattern)} {shlex.quote(path)} | head -n 200"

class CoderAgent(Agent):
    default_tools = ["run_command", "read_file", "write_file", search_code]
    def system_prompt(self, task):
        return "You are a careful senior engineer..."
```

```yaml
agent: {type: plugins:CoderAgent}
reward: {shaping: [plugins:fewer_turns]}   # اختياري: مكافأة صغيرة فوق نتيجة التيستات
```

* `sandbox_tool`: الأداة بترجّع أمر shell بيشتغل جوه الكونتينر بنفس القيود والحماية.
* `host_tool`: الأداة بتشتغل عندك في بروسيس forge (حاسبة، توثيق، API) ومبتلمسش الكونتينر.
* الـ reward shaping بيتجمع على نتيجة التيستات ويتقص بين 0 و1، والغش لسه بيصفّر الـ reward.
* تقدر تعمل الأجنت والأدوات pip package وتسجلها بـ entry points (مثال كامل في `examples/custom_agent`).

قبل ما تأجّر GPU اعمل:

```bash
forge check-model Qwen/Qwen3-8B
```

بينزّل الـ tokenizer بس ويقولك: الـ chat template بيعرض أدواتك؟ TRL يعرف يقرا الـ tool calls بتاعته؟
الـ tool call بيرجع سليم بعد الـ parsing؟ ولو الموديل بيكتب الأدوات بصيغة مختلفة (Qwen3-Coder XML أو
Mistral) بيقولك تحط `model.tool_parser` على إيه. التفاصيل في [agents.md](agents.md).

## التعلم من المحاولات المحفوظة (من غير RL)

```bash
forge collect --endpoint https://my-teacher/v1 --endpoint-model big-model --attempts 4   # موديل كبير يحاول
forge learn sft      # الموديل الصغير يقلّد المحاولات الناجحة (distillation)
forge learn dpo      # يفضّل الناجحة على الفاشلة لنفس التاسك
forge eval --adapter runs/learn-sft-.../adapter
```

بيستخدم تاسكات التدريب بس، وآخر نسخة من كل تاسك، ومن غير أي محاولة فيها غش. ولو الـ teacher موديل API، اقرا شروط
المزود الأول لأن كتير منهم بيمنع تدريب موديلات تانية على مخرجاته.

**Curriculum:** لو حطيت `train.curriculum: learnability`، أثناء GRPO بيركز على التاسكات اللي الموديل بينجح فيها نص
الوقت تقريباً، لأن دي اللي بيتعلم منها، وبيقلل اللي بيحلها دايماً أو عمره ما بيحلها.

## الأوامر

| الأمر | بيعمل إيه |
|---|---|
| `forge init` | يعمل مشروع جديد |
| `forge doctor` | يفحص الجهاز والأجنت والـ plugins |
| `forge check-model` | يفحص الموديل يشتغل مع أدوات الأجنت بتاعك ولا لأ (من غير GPU) |
| `forge tasks new` | يعمل فولدر تاسك جديد فيه كل الملفات |
| `forge tasks pull` | يجيب تاسكات من فولدر أو repo ويقسمها train وtest لوحده |
| `forge tasks stats` | إحصائيات التاسكات |
| `forge validate` | يفحص التاسكات |
| `forge audit` | يحاول ينجح في التيستات **من غير** ما يحل التاسك، علشان يكشف التيستات الضعيفة |
| `forge failures` | المحاولات الفاشلة فشلت ليه (looping، وقت، أدوات، سياق...) |
| `forge try` | تتفرج على الأجنت وهو بيحل تاسك واحدة خطوة بخطوة |
| `forge collect` | موديل teacher (أو موديلك) يحاول في تاسكات التدريب وكل المحاولات تتحفظ |
| `forge learn sft` / `dpo` | تدريب من المحاولات المحفوظة: تقليد الناجحة، أو تفضيلها على الفاشلة |
| `forge serve` | يشغّل الأجنت المتدرب بـ vLLM ويكتب التعليمات والأدوات في `agent.json` |
| `forge eval` | يقيس أي موديل (محلي أو adapter أو API) |
| `forge run` | كل حاجة |
| `forge resume` | يكمّل رن وقف |
| `forge status` | حالة الرن والـ reward أثناء التدريب |
| `forge report` | يبني التقرير ويفتحه |
| `forge compare` | يقارن أكتر من رن (seeds أو تجارب مختلفة) |
| `forge traj` | يعرض ويصدّر المحاولات المحفوظة |
| `forge export` | يدمج الـ LoRA في الموديل، ويرفعه على Hugging Face لو عايز |
| `forge cleanup` | يمسح الكونتينرات اللي فضلت بعد crash |
