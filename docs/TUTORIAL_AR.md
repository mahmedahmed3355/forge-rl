# دليل عملي لاستخدام forge-rl — من التثبيت إلى أول تدريب

> دليل تعليمي خطوة بخطوة للمستخدم الجديد. الأوامر والأمثلة هنا مبنية على واجهة forge-rl الحالية؛ راجع ملاحظات الإصدار قبل الاعتماد على إعدادات GPU كبيرة أو ميزات ما زالت في خارطة الطريق.

## ماذا ستتعلم؟

بنهاية الدليل ستكون قادرًا على:

1. تثبيت forge-rl وتجهيز Docker وبيئة Python.
2. إنشاء مشروع Agent جديد وفهم ملف `forge.yaml`.
3. تجهيز مهام Harbor وتقسيمها إلى تدريب واختبار.
4. فحص المهام والموديل قبل استهلاك GPU.
5. تشغيل الـ pipeline ومتابعة التدريب.
6. قراءة التقرير والـ trajectories ومقارنة التجارب.
7. تخصيص Agent وأدواته، ثم تقييم النموذج الناتج.

## 1. افهم الصورة قبل تشغيل الأوامر

forge-rl يدرب **أوزان نموذج مفتوح** داخل Agent scaffold. الـ scaffold يحدد تعليمات الـ Agent والأدوات وعدد الخطوات وطريقة عرض المهمة. أثناء التقييم والتدريب، يستخدم النظام نفس الـ Agent scaffold حتى يكون القياس قريبًا من طريقة الاستخدام الفعلية.

```mermaid
flowchart TD
    U[المستخدم / المهمة] --> H[Agent scaffold]
    H --> P[Model policy]
    P --> L[LLM مفتوح الأوزان]
    L -->|رد أو Tool call| H
    H -->|تشغيل الأداة| E[Task container]
    E -->|الملاحظة والنتيجة| H
    E --> V[Verifier tests]
    V --> R[Reward]
    R --> T[GRPO / SFT]
    T -->|تحديث الأوزان| L
```

**المصطلحات الأساسية**

| المصطلح | المقصود |
|---|---|
| Agent scaffold | التعليمات، صياغة المهمة، الأدوات، وحدّ الأدوار |
| LLM / model | النموذج ذو الأوزان التي يجري تدريبها |
| Harness / loop | حلقة التشغيل التي تنسق الرسائل وطلبات الأدوات والنتائج |
| Task | مسألة عملية داخل مجلد Harbor |
| Verifier | الاختبارات التي تقيس نتيجة المهمة وتنتج reward |
| Rollout / trajectory | محاولة Agent واحدة، بما فيها الرسائل والأدوات والنتيجة |
| SFT | تدريب إشرافي على أمثلة ناجحة |
| GRPO | تدريب تفضيلي/تعزيزي على مجموعات محاولات ودرجاتها |
| LoRA | طريقة لتدريب Adapter صغير بدل تحديث كل أوزان النموذج |

> **مهم:** FlashAttention ليس مكوّنًا مطلوبًا لتشغيل forge-rl، وليس هو محرك توزيع التدريب. إنه تنفيذ محسّن لعملية Attention داخل بعض نماذج Transformer. كذلك، دعم Multi-GPU الفعلي يعتمد على توافق الموديل وإصدارات المكتبات والعتاد؛ اختبارات CI على CPU لا تثبت أداء GPU واسع النطاق.

## 2. المتطلبات

الحد الأدنى المعلن حاليًا:

- Linux.
- Python 3.10 أو أحدث.
- Docker يعمل ويمكن للمستخدم تشغيله.
- NVIDIA GPU وCUDA driver مناسبين لمراحل تشغيل الموديل والتدريب.
- مساحة تخزين كافية للموديل والـ checkpoints وصور Docker.

تحقق من الأدوات:

```bash
python --version
docker --version
docker info
nvidia-smi
```

إذا لم يتوفر GPU، يمكنك تنفيذ بعض خطوات إعداد المشروع وفحص المهام التي تحتاج Docker، لكن مراحل تشغيل الموديل والتدريب تحتاج بيئة GPU مناسبة. راجع [دليل السحابة](cloud.md) و[دليل Docker البعيد](remote-docker.md) لخيارات التشغيل الموثقة في المشروع.

## 3. تثبيت forge-rl

أنشئ بيئة افتراضية:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

ثبّت نسخة التدريب وvLLM:

```bash
pip install "terminal-forge-rl[train,vllm]"
```

أو ثبّت أحدث نسخة من المستودع:

```bash
pip install "terminal-forge-rl[train,vllm] @ git+https://github.com/mahmedahmed3355/forge-rl"
```

تأكد من أن الأمر متاح:

```bash
forge --help
forge --version
```

إذا فشل تثبيت حزمة GPU أو vLLM، لا تبدأ بتغيير إصدارات عشوائيًا. سجّل إصدار Python وPyTorch وCUDA driver ورسالة الخطأ، ثم راجع توافق الإصدارات في بيئتك.

## 4. إنشاء أول مشروع

أنشئ مشروعًا تجريبيًا يحتوي على مهام أمثلة:

```bash
forge init my-agent --examples
cd my-agent
```

المجلد الناتج يكون قريبًا من الشكل التالي:

```text
my-agent/
├── forge.yaml
├── tasks/
│   ├── train/
│   └── test/
└── plugins.py              # تضيفه أنت عند تخصيص Agent أو الأدوات
```

افحص الجهاز والمشروع:

```bash
forge doctor
```

يعرض الأمر مشكلات البيئة مثل Docker وGPU والحزم ومجلدات المهام وإعدادات الـ Agent والـ plugins. عالج الأخطاء قبل الانتقال إلى التدريب.

## 5. افهم تقسيم train وtest

هذه أهم قاعدة في التجربة:

- `tasks/train/`: مهام يسمح باستخدامها في المعايرة والتدريب.
- `tasks/test/`: مهام محفوظة لقياس التعميم، ولا تدخل في التدريب.

لا تنقل مهام الاختبار إلى التدريب بعد رؤية نتائجها؛ وإلا لن يكون قياس التحسن مستقلًا.

### شكل مهمة Harbor

```text
my-task/
├── task.toml
├── instruction.md
├── environment/
│   └── Dockerfile
├── tests/
│   └── test.sh
└── solution/
    └── solve.sh
```

- `task.toml`: بيانات المهمة والموارد والمهلات وإعدادات البيئة والـ verifier.
- `instruction.md`: ما يراه الـ Agent ويُطلب منه إنجازه.
- `environment/`: صورة Docker والملفات التي يحتاجها الـ Agent.
- `tests/`: الاختبارات التي تقيس النتيجة وتكتب reward.
- `solution/`: الحل المرجعي المستخدم في التحقق من صحة المهمة، وليس ملفًا يجب كشفه للـ Agent.

### إنشاء مهمة جديدة

```bash
forge tasks new fix-nginx-config --category ops --difficulty medium
```

افتح الملفات التي أنشأها الأمر وأكمل TODOs. تأكد أن الاختبار يقيس **النتيجة المطلوبة** وليس أوامر بعينها، وأن الحل المرجعي ينجح فعلًا.

يمكنك استيراد مجموعة مهام:

```bash
forge tasks pull https://github.com/ORG/TASKS --path tasks --test-fraction 0.2
forge tasks stats
```

استبدل الرابط بمستودع مهام تثق به. راجع [دليل كتابة المهام](tasks.md) و[توافق Harbor](harbor-compatibility.md) للتفاصيل والقيود المدعومة.

## 6. فحص المهام قبل التدريب

شغّل:

```bash
forge validate
```

التحقق يفحص بنية المهمة وبناء صورة البيئة ونجاح الحل المرجعي، ويتأكد أن عدم فعل أي شيء لا يحقق النجاح، ويبحث عن تسريب الحل أو الاختبارات وعن تشابه train/test.

لا تتجاوز مهمة فشلت في التحقق لمجرد أن بقية المهام نجحت. أصلح المهمة أو استبعدها، ثم أعد التحقق.

لعرض إحصائيات التقسيم:

```bash
forge tasks stats
```

## 7. اختيار النموذج وفحص توافقه

يمكن استخدام موديل مفتوح الأوزان من Hugging Face أو مسار محلي يحتوي على الأوزان. مثال:

```yaml
model:
  name: Qwen/Qwen3-4B
```

قبل استئجار GPU أو تنزيل موديل كبير، افحص توافق الـ tokenizer والـ chat template واستدعاءات الأدوات:

```bash
forge check-model Qwen/Qwen3-4B
```

هذا الفحص لا يحتاج تشغيل تدريب على GPU؛ لكنه ينزّل إعدادات الموديل والـ tokenizer اللازمة للفحص. إذا كان الموديل يستخدم تنسيق tool calls خاصًا، راجع [دليل Agents](agents.md) وخيارات `model.tool_parser`.

**ملاحظة حول API models:** موديلات مثل GPT أو Claude أو Gemini التي لا تتيح أوزانها لا يمكن تحديث أوزانها مباشرة بواسطة forge-rl. يمكن أن تعمل كـ teacher في warm-up، أو يمكن تقييمها عبر endpoint، لكن التدريب الفعلي على الأوزان يحتاج موديلًا مفتوح الأوزان.

## 8. إعداد forge.yaml

ابدأ بإعداد صغير وواضح بدلًا من تجربة إعدادات كثيرة في أول تشغيل:

```yaml
model:
  name: Qwen/Qwen3-4B

agent:
  max_turns: 20
  command_timeout_sec: 120

warmup:
  enabled: auto

train:
  max_steps: 20
  num_generations: 4
  learning_rate: 1.0e-5
  use_vllm: false
  lora:
    enabled: true

eval:
  attempts: 2
  k: [1, 2]
```

هذا مثال تعليمي لتجربة صغيرة، وليس إعدادًا موصى به لكل GPU أو موديل. قد تحتاج إلى تقليل حجم الموديل أو أطوال السياق أو أحجام الدُفعات حسب الذاكرة المتاحة. راجع [مرجع الإعدادات](configuration.md) لمعرفة كل خيار والقيمة الافتراضية.

يمكن تمرير override من سطر الأوامر دون تعديل الملف:

```bash
forge run -s train.max_steps=10 -s model.name=Qwen/Qwen3-4B
```

## 9. تشغيل أول تجربة

بعد نجاح `forge doctor` و`forge validate` و`forge check-model`، شغّل:

```bash
forge run
```

المراحل الأساسية:

```mermaid
flowchart TD
    A[validate tasks] --> B[baseline على test]
    B --> C[calibrate على train]
    C --> D[warm-up SFT عند الحاجة]
    D --> E[GRPO training]
    E --> F[evaluate checkpoints على test]
    F --> G[report]
```

| المرحلة | وظيفتها |
|---|---|
| validate | التأكد من أن المهام قابلة للتقييم |
| baseline | قياس النموذج قبل التدريب على test |
| calibrate | معرفة المهام التي ما زال أمام النموذج مجال ليتعلمها |
| warm-up | SFT على محاولات ناجحة عند الحاجة |
| train | تدريب GRPO متعدد الخطوات |
| evaluate | قياس checkpoints على test المحجوز |
| report | إنشاء تقرير النتائج |

التدريب قد يستغرق وقتًا وتكلفة GPU؛ ابدأ بتجربة صغيرة وتأكد من صحة المسار قبل رفع `max_steps`.

## 10. متابعة التشغيل واستكماله

أثناء أو بعد التشغيل:

```bash
forge status
forge report --open
```

إذا توقف التشغيل، استخدم:

```bash
forge resume
```

إذا بقيت حاويات بعد تعطل غير متوقع:

```bash
forge cleanup
```

لا تحذف مجلد `runs/` أو `.forge/` قبل حفظ ما تحتاجه؛ فقد يحتويان على checkpoints وحالة التشغيل والـ trajectories.

## 11. قراءة التقرير بطريقة صحيحة

التقرير يوجد عادة في:

```text
runs/<run-name>/report/
├── report.html
├── report.md
└── report.json
```

ركز على:

- أداء النموذج الأساسي مقارنة بالنموذج بعد التدريب.
- النتائج على **held-out test tasks** وليس reward التدريب وحده.
- النتائج حسب فئة المهمة وكل مهمة منفردة.
- منحنى التعلم عبر checkpoints.
- حالات timeout ونفاد الأدوار وأعلام محاولات التلاعب.
- فترات الثقة وحجم العينة؛ لا تفسّر فرقًا صغيرًا من عدد قليل من المحاولات على أنه تحسن مؤكد.

## 12. تخصيص Agent وإضافة أدوات

يمكنك استبدال الـ Agent الافتراضي بكلاس Python. أنشئ `plugins.py` بجوار `forge.yaml`:

```python
from forge_rl.agents import Agent


class CoderAgent(Agent):
    name = "coder"
    default_tools = ["run_command", "read_file", "write_file"]

    def system_prompt(self, task):
        return (
            "You are a careful senior engineer. "
            "Inspect files before editing and test your changes."
        )

    def user_prompt(self, task):
        return f"[{task.category}] {task.instruction}"

    @property
    def max_turns(self):
        return 30
```

اربطه في `forge.yaml`:

```yaml
agent:
  type: plugins:CoderAgent
```

ثم افحص توافق الموديل مرة أخرى:

```bash
forge doctor
forge check-model Qwen/Qwen3-4B
```

يمكن أيضًا إضافة `sandbox_tool` لأداة تعمل داخل حاوية المهمة، أو `host_tool` لأداة تعمل في عملية forge نفسها. راجع أمثلة الأمان والتواقيع في [دليل Agents](agents.md) قبل كتابة أدوات مخصصة.

## 13. Trajectory Store والتعلم من المحاولات

يحفظ forge-rl محاولات التقييم والمعايرة والـ warm-up والـ GRPO في مخزن المشروع:

```bash
forge traj stats
forge traj ls
forge traj show <trajectory-id>
```

يمكن تصدير أمثلة التدريب:

```bash
forge traj export successes.jsonl --format sft
forge traj export preferences.jsonl --format pairs
```

كما يمكن جمع محاولات من teacher ثم تدريب Adapter باستخدام SFT أو DPO:

```bash
forge collect --teacher
forge learn sft
forge learn dpo
```

راجع [دليل Trajectory Store](replay.md) لمعرفة صيغ التصدير وشروط اختيار المحاولات. لا تستخدم مخرجات teacher قبل مراجعة شروط مزود النموذج.

## 14. مقارنة التجارب

لا تعتمد على تشغيل واحد. جرّب seeds متعددة أو غيّر إعدادًا واحدًا في كل مرة:

```bash
for seed in 1 2 3; do
  forge run --name seed-$seed -s train.seed=$seed
done

forge compare seed-1 seed-2 seed-3
```

للمقارنة العادلة، ثبّت مجموعة test والإعدادات الأخرى قدر الإمكان، ولا تختَر أفضل نتيجة فقط وتُهمل بقية المحاولات. اقرأ [دليل التجارب](experiments.md).

## 15. تصدير النموذج وتشغيله

بعد اكتمال التدريب، يمكنك دمج LoRA وتصدير النموذج:

```bash
forge export
```

ولتشغيل النموذج المدرب باستخدام vLLM:

```bash
forge serve
```

راجع مخرجات الأمر وملف `agent.json` الناتج؛ فالتشغيل يحتاج إعدادات serving مناسبة للموديل وبيئة GPU. لا تفترض أن نموذج API مغلق يمكن تصديره أو دمج أوزانه.

## 16. أخطاء شائعة

| المشكلة | ابدأ بالفحص التالي |
|---|---|
| Docker لا يعمل | `docker info` ثم صلاحيات المستخدم وخدمة Docker |
| لا يظهر GPU | `nvidia-smi` وتوافق driver وبيئة PyTorch |
| المهمة تفشل في validate | اقرأ تقرير المهمة وافحص Dockerfile وoracle وtest.sh |
| الموديل لا ينفذ tool calls | `forge check-model` و`model.tool_parser` وchat template |
| نفاد VRAM | استخدم موديلًا أصغر أو قلل طول السياق والـ batch وراجع إعدادات LoRA |
| التدريب لا يظهر تحسنًا | افحص reward وتنوع المهام ومعدل النجاح وtrajectory store، ثم قارن على test |
| الرن توقف | `forge status` ثم `forge resume` بعد معالجة سبب التوقف |

## 17. حدود النسخة الحالية

قبل تخطيط تجربة إنتاجية، راجع قسم Status and roadmap في README. من المهم التمييز بين:

- وجود إعداد أو كود لتشغيل مرحلة تدريب.
- نجاح اختبار CPU smoke في CI.
- إثبات تشغيل فعلي على GPU واحد أو عدة GPUs.
- إثبات التوسع إلى Multi-Node.

هذه مستويات مختلفة من التحقق. لا تعتبر وجود Accelerate أو إعداد vLLM وحده دليلًا على أن كل سيناريو Multi-GPU أو Multi-Node تم اختباره على عتاد فعلي.

## مراجع داخل المشروع

- [README الرئيسي](../README.md)
- [الدليل العربي المختصر](GUIDE_AR.md)
- [Architecture](architecture.md)
- [Configuration](configuration.md)
- [Agents and tools](agents.md)
- [Writing tasks](tasks.md)
- [Harbor compatibility](harbor-compatibility.md)
- [Experiments](experiments.md)
- [Trajectory store](replay.md)
- [Cloud](cloud.md) · [Remote Docker](remote-docker.md)
