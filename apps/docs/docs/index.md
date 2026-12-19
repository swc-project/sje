---
pageType: home
hero:
  name: SJE
  text: JavaScript, compiled ahead of time.
  tagline: A JavaScript runtime built on SWC Next. Run scripts, save bytecode, or compile to native code with Cranelift.
  image:
    src: /chip.svg
    alt: An exploded view of a processor with SJE etched into the top layer
  actions:
    - text: Get started
      link: /guide/getting-started
      theme: brand
    - text: CLI reference
      link: /cli
      theme: alt
features:
  - title: Run JavaScript
    icon: /terminal.svg
    details: Evaluate an expression, run a script, or run an ES module in the bytecode virtual machine.
  - title: Save bytecode
    icon: /layers.svg
    details: Compile a script once to a .sjec file. Load it directly to skip parsing and bytecode generation on later runs.
  - title: Build native executables
    icon: /cpu.svg
    details: Use Cranelift to compile a script ahead of time into an executable or a .o file for your platform. No machine code is generated at run time.
---
