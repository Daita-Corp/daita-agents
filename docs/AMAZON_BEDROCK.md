# Amazon Bedrock

Daita can call models through your own AWS account on Amazon Bedrock. Calls are
billed to that account, stay in the region you choose, and use the AWS
credentials already on your computer. Daita saves no AWS key.

The models you can pick come from your account, not from a list in Daita. When
AWS adds a model to Bedrock, it appears in Daita's picker once AWS lists it in
your region.

## Before you start

You need:

- An AWS account with Bedrock available in your region.
- AWS credentials on this computer, in one of these forms:
  - a profile in `~/.aws/config` or `~/.aws/credentials`, either the default
    profile or one you name during setup;
  - an AWS IAM Identity Center (SSO) login on such a profile, made with
    `aws sso login` or `aws sso login --profile <name>`;
  - a `credential_process` entry on such a profile;
  - an instance or container role, when Daita runs on AWS.
- An identity allowed to list and call Bedrock models (see
  [the IAM policy](#iam-policy) below).

The Daita host runs in the background and receives only `PATH`. It does not see
variables you set in a shell, such as `AWS_PROFILE`, `AWS_REGION` or
`AWS_ACCESS_KEY_ID`. Name the profile in setup instead of setting
`AWS_PROFILE`.

## Set up a model

1. Run `daita` and open model setup (`/model`).
2. Choose **Amazon Bedrock**.
3. Type your region, for example `us-east-1`. For a VPC or FIPS endpoint, type
   the full endpoint URL, such as
   `https://vpce-0123.bedrock-runtime.us-east-1.vpce.amazonaws.com`.
4. If you sign in with a named profile, type its name in **AWS profile**, for
   example `prod`. Leave it blank to use the default profile.
5. Select **Choose from available models**. Daita lists the models your account can use
   in that region. The list is searchable.
6. Pick a model. Its context window and output limit are filled in for you:
   from Daita's own reviewed models where it has one, otherwise from
   [models.dev](https://models.dev), a public catalog of model limits. The list
   shows which source each model's limits come from. Check them before saving.
   A model neither source knows asks you to enter them from its page in the
   Bedrock console.
7. Pick a reasoning level if one is offered.
8. Select **Validate and save**. Daita makes one small tool call to check that
   the model works before saving.

You can also type a model ID in **Model ID** instead of using the list.

### Named profiles

Daita saves the profile name in your operating system's keychain, as it does
for API keys, and never in the agent's settings file. It holds only the name:
AWS credentials stay in `~/.aws`, and Daita reads them through that profile
when it calls Bedrock. Each agent uses its own profile, so two agents can use
two AWS accounts at once. To switch back to the default profile, open model
setup and save with **AWS profile** blank; Daita removes the saved name.

When an SSO session expires, run `aws sso login --profile <name>` again. Daita
reports an expired session as missing or expired AWS credentials.

### Where filled-in limits come from

While it lists your models, setup also downloads `https://models.dev/api.json`
(about 7 MB). The request carries nothing about you or your account. If
models.dev can't be reached within 10 seconds, setup still lists your models
and asks for the limits it couldn't fill in. models.dev is a third-party
catalog: its limits are checked for sane ranges and shown before you save, but
Daita doesn't verify them against AWS. If a long run fails with "exceeds the
model's context window", lower the saved context window.

### What the list shows

- **Inference profiles come first.** IDs such as `us.anthropic.claude-…` or
  `global.anthropic.claude-…` route your request within a geography, or
  globally. Most newer models can be called only this way.
- **Your own application inference profiles** are listed by ARN, ahead of the
  others.
- **A bare model ID**, such as `amazon.nova-lite-v1:0`, is listed only when it
  can be called directly and no inference profile already covers it.
- **Older models** are listed last. AWS may charge more for models in extended
  access.
- **Not listed:** embedding, image, rerank and speech-output models, and
  models available only through provisioned throughput.

A `global.` profile may route your request to any commercial AWS region. Choose
a geographic profile, such as `us.` or `eu.`, when data must stay in one
geography. Daita never moves a request to a region or model you didn't pick.

### Access warnings

Being listed doesn't guarantee your account can call a model. When AWS reports
no access agreement for the model you pick, setup warns you before validating.
Validating may start an AWS Marketplace subscription for that model, or be
refused. Some models also need account-level access from AWS. If validation
says the account can't call the model, pick another one or contact AWS.

## Model thinking

Some models write out their reasoning before answering. Amazon Nova Lite, Pro
and Micro (the first-generation Nova models) write it as `<thinking>…</thinking>`
text whenever tools are available, which is on every Daita run. AWS has no
setting to turn this off. Claude and Nova 2 models return reasoning separately.

Daita keeps that thinking out of the answer, both while it streams and in the
saved conversation, and stores it alongside the answer instead. To see it, open
model setup (`/model`), choose **Amazon Bedrock**, and select **Model thinking:
hidden** to switch it to **shown**: each answer then shows a "Thinking:" note
above it. Select it again to hide it. The switch takes effect at once, without
saving the model, and applies to every agent on this computer.

The model writes its thinking either way, so it still counts as output tokens
and AWS bills for it. For less of it, choose a Nova 2 model over a
first-generation Nova model.

## IAM policy

The identity Daita uses needs these actions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListModelsDuringSetup",
      "Effect": "Allow",
      "Action": [
        "bedrock:ListFoundationModels",
        "bedrock:ListInferenceProfiles",
        "bedrock:GetFoundationModelAvailability"
      ],
      "Resource": "*"
    },
    {
      "Sid": "CallModels",
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:CountTokens"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/*",
        "arn:aws:bedrock:*:*:inference-profile/*",
        "arn:aws:bedrock:*:*:application-inference-profile/*"
      ]
    }
  ]
}
```

`bedrock:GetFoundationModelAvailability` is optional. Without it, setup skips
the access warning. The first call to a model from another vendor may start an
AWS Marketplace subscription, which needs `aws-marketplace:Subscribe` and
`aws-marketplace:ViewSubscriptions` on the calling identity, or an
administrator who has already subscribed the account.

## Costs and limits

- Bedrock calls are billed by AWS to your account at Bedrock's rates.
- **Daita does not know Bedrock prices.** It records the tokens each run uses,
  but reports cost as unavailable. A run or routine with a dollar limit is
  refused on a Bedrock model. Use token and step limits instead.
- **To see what Bedrock cost you, use AWS Billing or Cost Explorer.** They show
  what AWS actually charged, including any negotiated rates. To see spend for
  one agent, give it an application inference profile with cost-allocation
  tags, and pick that profile in model setup. Daita doesn't count tokens ahead
  of requests or cache prompts on application inference profiles, and their ARN
  contains your account ID, which then appears in the agent's settings and
  transcripts.
- Claude models count their input before each request, so token limits are
  checked before the request is sent. Other models are checked against the
  usage they report.
- Claude models cache the system prompt, tools and conversation. Amazon Nova
  models cache the system prompt only. Cached tokens count toward input tokens,
  and a cache read counts at a tenth toward token limits.

## Troubleshooting

| Message | What to do |
| --- | --- |
| AWS credentials for Amazon Bedrock are missing or expired | Run `aws sso login` (with `--profile <name>` for a named profile), or check that the profile named in setup exists in `~/.aws/config`. |
| This AWS identity cannot list Bedrock models | Allow `bedrock:ListFoundationModels` and `bedrock:ListInferenceProfiles`, or type a model ID. |
| This AWS account cannot call this Bedrock model | Check `bedrock:InvokeModel` for the model, its AWS Marketplace subscription, and the account's model access. |
| Bedrock base_url must name one AWS region | Type a region such as `us-east-1`, or an endpoint URL that contains the region. |
| A run stops with `cost_limit_unpriced_route` | The run or routine has a dollar limit, which a Bedrock model can't honour. Remove the dollar limit and use token or step limits. |

Daita never shows AWS error text, which can contain account IDs and ARNs. To
see AWS's own message, run the same call with the AWS CLI, for example
`aws bedrock list-foundation-models --region us-east-1`.
