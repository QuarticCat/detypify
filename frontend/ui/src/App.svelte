<script lang="ts">
    import { Detypify, ortEnv } from "detypify-service";
    import { Navbar, NavBrand, NavLi, NavUl, NavHamburger } from "flowbite-svelte";
    import { Spinner, DarkMode, Tooltip, ToolbarButton } from "flowbite-svelte";
    import { GithubSolid } from "flowbite-svelte-icons";
    import Router, { router } from "svelte-spa-router";
    import { wrap } from "svelte-spa-router/wrap";
    import { fade } from "svelte/transition";

    import logo from "../../../assets/logo.svg";
    import Contrib from "./routes/Contrib.svelte";
    import FAQ from "./routes/FAQ.svelte";
    import Home from "./routes/Home.svelte";
    import NotFound from "./routes/NotFound.svelte";
    import Symbols from "./routes/Symbols.svelte";

    ortEnv.wasm.numThreads = 1;
    ortEnv.wasm.wasmPaths = import.meta.env.VITE_ORT_DIST_URL;
</script>

<Navbar>
    <NavBrand href="#/">
        <img src={logo} alt="" aria-hidden="true" class="mx-3 h-8" />
        <span class="self-center text-2xl font-semibold whitespace-nowrap dark:text-white">Detypify</span>
    </NavBrand>
    <div class="flex">
        <NavUl activeUrl={"#" + router.location}>
            <NavLi href="#/">Home</NavLi>
            <NavLi href="#/symbols">Symbols</NavLi>
            <NavLi href="#/contrib">Contrib</NavLi>
            <NavLi href="#/faq">FAQ</NavLi>
        </NavUl>

        <ToolbarButton size="lg" class="my-auto" href="https://github.com/QuarticCat/detypify">
            <GithubSolid size="lg" />
        </ToolbarButton>
        <Tooltip class="dark:bg-gray-900" placement="bottom">View on GitHub</Tooltip>

        <DarkMode size="lg" class="my-auto" />
        <Tooltip class="dark:bg-gray-900" placement="bottom">Toggle dark mode</Tooltip>

        <NavHamburger />
    </div>
</Navbar>

{#await Detypify.create()}
    <div class="ui-container min-h-80">
        <Spinner size="16" class="self-center" />
    </div>
{:then session}
    {@const routes = {
        "/": wrap({ component: Home, props: { session } }),
        "/symbols": Symbols,
        "/contrib": Contrib,
        "/faq": FAQ,
        "*": NotFound,
    }}
    {#key router.location}
        <div class="ui-container" in:fade={{ duration: 50, delay: 50 }} out:fade={{ duration: 50 }}>
            <Router {routes} />
        </div>
    {/key}
{/await}
