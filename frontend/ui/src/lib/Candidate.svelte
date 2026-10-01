<script lang="ts">
    import type { SymbolInfo } from "detypify-service";
    import { Avatar, P } from "flowbite-svelte";

    import Card from "./Card.svelte";
    import CopyButton from "./CopyButton.svelte";

    const { info }: { info: SymbolInfo } = $props();
</script>

<Card>
    {@const escape = `\\u{${info.char.codePointAt(0)?.toString(16).toUpperCase().padStart(4, "0")}}`}
    {@const shorthand = info.shorthand ?? info.markupShorthand ?? info.mathShorthand}
    {@const shorthandKind = info.markupShorthand ? "markup" : info.mathShorthand ? "math" : ""}

    {#snippet copy(text: string)}
        <CopyButton {text}>
            <code class="text-base font-medium">
                {text}
            </code>
        </CopyButton>
    {/snippet}

    <CopyButton text={info.char}>
        <Avatar cornerStyle="rounded" size="lg" class="font-[NewCMMath-Detypify] text-5xl">
            {info.char}
        </Avatar>
    </CopyButton>
    <div class="flex flex-col gap-y-1">
        <P>
            Name:
            {#each info.names as name, i}
                {i ? " | " : ""}{@render copy(name)}
            {/each}
        </P>
        <P>
            Escape: {@render copy(escape)}
        </P>
        {#if shorthand}
            <P>
                Shorthand: {@render copy(shorthand)}
                {#if shorthandKind}
                    <span class="text-sm text-gray-500">({shorthandKind})</span>
                {/if}
            </P>
        {/if}
    </div>
</Card>
