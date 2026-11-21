# Original Inkling 2 Mini template fixture

Unmodified `chat_template.jinja` from Thinking Machines Lab:
https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/chat_template.jinja

SHA-256: `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`.
This matches the original Mini template hash recorded by native qualification.
The pinned model repository declares Apache-2.0; its license text is retained
in this directory. The native Small stand-in is not this fixture.

Training `generation` tags are no-ops for inference in the native renderer.
Their test-only Jinja extension does not add support to TLlama's local text
completion renderer. Public chat forwards structured messages to native Jinja.
