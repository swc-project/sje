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
    details: Evaluate an expression, run a script, or run an ES module. SJE uses the virtual machine for functions it can't compile to native code.
  - title: Save bytecode
    icon: /layers.svg
    details: Compile a script once to a .sjec file. Load it directly to skip parsing and bytecode generation on later runs.
  - title: Build native objects
    icon: /cpu.svg
    details: Use Cranelift to generate a native .o file for your platform. Inspect the machine code with standard tools.
---
