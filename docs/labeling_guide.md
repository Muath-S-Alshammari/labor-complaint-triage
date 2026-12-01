# Labeling guide

Every complaint gets one category and one urgency. Labels are Arabic strings and must match
the names below exactly.

## Categories

| Label | Scope |
|---|---|
| الأجور | Money the employer owes or took: salary delay or stop, deductions, overtime pay, commissions, allowances, end-of-service pay. |
| بيئة العمل | Conditions and treatment at work: harassment, insults, assault, work injury, unsafe site, housing conditions, surveillance, unpaid mandatory meetings after hours. |
| العقود | The employment relationship itself: contract terms, renewal, job title, dismissal, forced resignation or settlement, documents withheld by the employer, iqama renewal, absence reports, travel bans. |
| التوظيف | Getting a job: job ads, interviews, rejection, discrimination in hiring, recruitment offices and fees, visa fraud, fake Saudization registration. |
| الإجازات | Leave: annual, sick, marriage, holiday leave, leave balance, exit/re-entry for leave, work on official holidays. |

Examples:

- الأجور: "الراتب له شهر ونص ما نزل", "خصموا علي 800 ريال بدون سبب", "ما صرفوا لي مكافأة نهاية الخدمة"
- بيئة العمل: "المشرف يسبني قدام العمال", "نشتغل بالشمس الظهر بدون مويه ولا ظل", "السكن فيه عشرين عامل بغرفة وحدة"
- العقود: "فصلوني بدون سبب وباقي على عقدي سنة", "رفعوا علي بلاغ تغيب كيدي", "الكفيل ماسك جوازي"
- التوظيف: "رفضوني عشان جنسيتي", "طلبوا مني 3000 ريال عشان يوظفوني", "الاعلان طلع وهمي"
- الإجازات: "رفضوا اجازتي السنوية للسنة الثانية", "رصيدي في النظام ما يطابق الواقع", "داومت العيد بدون تعويض"

## Urgency

| Label | When |
|---|---|
| عاجل | Risk to safety or dignity, or total deprivation: harassment, assault, passport or iqama withheld, salary stopped for 2 months or more, travel ban, hazardous conditions. |
| متوسط | Ongoing financial or contractual harm without direct danger, or discrimination in hiring, or retaliation: illegal deduction, salary delay under 2 months, arbitrary dismissal, denied entitled leave. |
| عادي | Inquiries, minor or administrative issues. |

## Rules

1. Category follows the main harm the complainant wants fixed, not every topic mentioned.
   "Fired me and did not pay my last salary" is العقود if the dismissal is the complaint,
   الأجور if the unpaid salary is.
2. Urgency follows the most severe trigger present. A leave complaint that also mentions a
   withheld passport is عاجل.
3. "Salary stopped" means no salary at all. Partial payment or a late salary is a delay
   (متوسط) unless nothing has been paid for 2 months or more.
4. Judge the facts stated, not the tone. Angry wording about a minor issue stays عادي.
5. A question with no harm described ("هل يحق للشركة...") is عادي, whatever the topic.

## Boundary cases

This table matches how the test set is labeled. Where it and the general rules disagree, the
table wins. "Rubric" means the urgency comes from the urgency table above.

| Case | Category | Urgency |
|---|---|---|
| Passport or iqama withheld by the employer | العقود | عاجل |
| Passport or iqama withheld by a recruitment office | التوظيف | عاجل |
| Iqama expired and the employer will not renew | العقود | عاجل |
| Absence report (بلاغ تغيب) or a malicious case causing a travel ban | العقود | عاجل |
| Exit/re-entry refused so the worker cannot take leave | الإجازات | عاجل |
| Forced resignation or forced final settlement | العقود | عاجل if coercion or confinement, otherwise rubric |
| Any dismissal, including retaliation | العقود | متوسط |
| Hiring discrimination (nationality, gender, age, disability, tribe) | التوظيف | متوسط |
| End-of-service pay, overtime pay, commissions, allowances | الأجور | rubric |
| Money owed but unpaid or underpaid vs the contract (salary below contract, annual raise not applied, allowance in contract not paid) | الأجور | rubric |
| A change to the contract terms themselves (renewed at a lower salary, terms rewritten) | العقود | rubric |
| Whole salary deducted, leaving nothing to live on | الأجور | عاجل |
| Leave days deducted from salary, or unpaid leave balance at contract end | الإجازات | rubric |
| Work on a holiday or weekend | الأجور if compensation is asked as money; الإجازات if asked as a day off | rubric |
| Work injury, unsafe site, housing conditions, harassment | بيئة العمل | rubric |
| Unpaid mandatory meetings after hours | بيئة العمل | rubric |
| Fake Saudization registration, visa fraud, recruitment fees | التوظيف | rubric |
