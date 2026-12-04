# Slide 9: programming paradigms, questions and short answers

Only what is on the slide. Say the answer in one or two sentences, then stop.

## Functional programming

**Q: What makes a function "pure"?**
A: Same input, same output, and it changes nothing outside itself.

**Q: What is lazy about `pick_sharpest`?**
A: It's a generator. It gives one frame at a time, only when asked, so a long video never sits in memory all at once.

**Q: Why is that a good fit?**
A: A video is a stream of frames. A generator handles a stream naturally.

## Higher-order functions

**Q: What is a higher-order function?**
A: A function that takes another function as an argument, or returns one.

**Q: Where do you use them?**
A: `groupby` takes a key function, `max` takes `key=sharp`, `reduce` takes the step function, and the viewer uses
`map` throughout.

## Immutability

**Q: What does immutable mean in your code?**
A: Nothing is changed in place. The pipeline's records are frozen, and each step returns a new one.

**Q: Show me on the slide.**
A: The reducer: `return {...s, t: a.t}` makes a new state with the new time. It never edits the old state.

**Q: Why does it matter?**
A: No step can quietly change data another step depends on. That makes each part easy to test.

## Function composition

**Q: What is function composition here?**
A: The pipeline is a chain of stages, where each stage's output is the next stage's input.

**Q: What is a fold?**
A: `reduce` runs the stages in order and carries one value through them, the build.

**Q: What happens when a stage fails?**
A: It returns `Err` instead of `Ok`. Every later stage passes the `Err` along untouched, so the run stops at the first
error and reports which stage failed.

## Logic programming

**Q: Read the Prolog rule out loud.**
A: A thing appeared in visit C2 if C2 is the visit right after C1, the thing is seen in C2, and it is not seen in C1.

**Q: What does `\+` mean?**
A: "Not provable." If Prolog can't prove the thing was seen in C1, it counts as not there.

**Q: What is backtracking?**
A: When you ask for another answer, Prolog undoes its last choice and tries the next one. That's how one rule returns
every thing that appeared.

**Q: Why Prolog for this?**
A: "Appeared" and "missing" are relations between visits. In Prolog, the rule is the definition, with no loops to
write.

## Imperative programming

**Q: Where is the imperative code?**
A: In one thin outer layer that runs the GPU tools, writes files and reads the phone's sensors.

**Q: Why keep it separate?**
A: Those are side effects and can't be pure. Keeping them at the edge keeps the rest pure and testable.

**Q: Where are objects?**
A: Libraries that hold GPU state: three.js, Spark and PyTorch. I use them at the edges.

## The description line ("small and testable")

**Q: How do you test it?**
A: Unit tests in all three languages. For the pure Python functions I also use property tests, which try hundreds of
random inputs.
