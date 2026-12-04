<script lang="ts">
    import type { Strokes } from "detypify-service";
    import { Detypify, inferSyms } from "detypify-service";
    import { Alert, Button } from "flowbite-svelte";
    import { fly } from "svelte/transition";

    import Candidate from "../lib/Candidate.svelte";
    import Canvas from "../lib/Canvas.svelte";

    const { session }: { session: Detypify } = $props();

    let strokes: Strokes = $state([]);
    let candidates: number[] = $state([]);
    let numToShow = $state(5);

    // Measure the whole drawing before normalization can magnify a few pixels of jitter.
    function hasInferenceSpan(strokes: Strokes): boolean {
        const minSpan = 3;
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;
        for (const stroke of strokes) {
            for (const [x, y] of stroke) {
                minX = Math.min(minX, x);
                maxX = Math.max(maxX, x);
                minY = Math.min(minY, y);
                maxY = Math.max(maxY, y);
                if (maxX - minX > minSpan || maxY - minY > minSpan) return true;
            }
        }
        return false;
    }

    // Every time stroke changes, reset numToShow and infer candidates.
    $effect(() => {
        numToShow = 5;

        if (!hasInferenceSpan(strokes)) {
            candidates = [];
            return;
        }

        session.infer(strokes).then((scores) => {
            candidates = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
        });
    });
</script>

<div class="ui-sub-container w-80">
    <Canvas bind:strokes />
    {#if "brave" in navigator}
        <Alert color="yellow" border dismissable>
            If you are using Brave, please turn off Shields for this site, or it won't work properly.
        </Alert>
    {/if}
</div>

<div class="ui-sub-container w-100">
    {#each candidates.slice(0, numToShow) as i (i)}
        <Candidate info={inferSyms[i]} />
    {/each}
    {#if candidates.length > 0}
        <div
            in:fly|local={{ x: 20, duration: 50, delay: 50 }}
            out:fly|local={{ x: 20, duration: 50 }}
            class="w-fit self-center"
        >
            <Button outline size="sm" onclick={() => (numToShow += 5)}>Show More</Button>
        </div>
    {/if}
</div>
