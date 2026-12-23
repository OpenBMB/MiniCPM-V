# DuFlex: Designing Agents for Full\-Duplex Omnimodal Models

Imagine that one day, you’re practicing a piece of music with an AI\.

**“A little slower\.”** You keep playing as you speak\. Your AI practice partner slows the accompaniment right away and circles the two bars on the score where you rushed ahead of the beat\. It counts softly while listening to you play\. Only after you’ve played those bars twice in a row at a steady tempo does it gradually bring the tempo back up\. The next day, you warm up together with those same two bars\.

To build an AI practice partner like this, we’d clearly need a full\-duplex omnimodal model that can understand which fingers you’re using to play each note, hear the rhythm of your playing, and listen as it speaks\. But would that be enough?

# DuFlex: Designed for Full\-Duplex Agents

Clearly, we’d need more\.

How does a sequence of tokens from the model become a circle on a score or a change in the tempo of the accompaniment? How do you bring months of practice history into the model’s input? How do you account for each learner’s habits and preferences?

The answers can vary dramatically from one application to the next\. We want developers to be free to decide what works best for theirs\.

**All of this requires the underlying model itself to be sufficiently customizable\.** The model needs to understand the role and goals developers give it, learn how to act in different situations, and follow the behavioral and interaction rules defined by developers even as the sights and sounds around it keep changing\.

**We want developers to have as much freedom to shape how an agent perceives the world and interacts with people as they do to shape how it thinks and acts\.**

That’s why we’re introducing **DuFlex**, a flexible paradigm for customizing interactions with full\-duplex models\. We’ve taken the first steps toward putting this paradigm into practice in MiniCPM\-o 5\.5\. DuFlex gives developers fine\-grained control over both how a full\-duplex agent behaves and how people interact with it\.

- **What should the agent see?** How wide should its field of view be? It could use a camera to observe the world around you or follow along as you browse your screen\. Within a given scene, where should it focus? Which changes should it track continuously, and which details need its attention only when you ask about them?

- **How should it listen and speak?** Along with the music your microphone picks up as you play, should the agent hear the accompaniment in your headphones? When several sounds overlap, which should it listen for and which can it tune out? When should it speak up, when should it listen quietly, and when should it act without saying a word?

- **What should the agent do, and what form should its presentation take?** What knowledge and experience should inform its decisions? Which strategies and resources should it use to get the job done? When should it demonstrate something as it explains, simply highlight a spot on the screen, or perform the action for you?

# Exploring DuFlex Together

So how can developers bring these ideas to life?

Developers already make similar choices when building Coding Agents and Working Agents\. Beyond the capabilities of the model itself, key design decisions include how to manage context, plan and carry out complex tasks, draw on external resources, and coordinate multiple agents\. Different system designs can produce very different agents even when they use the same language model\. **These design principles also apply to full\-duplex omnimodal interactions\.**

What sets full\-duplex interaction apart is that the agent keeps taking in new information as it thinks, speaks, and acts\. Before a tool call finishes, the user may have changed their mind or the object the agent was tracking may have moved\. As it acts, the agent needs to keep observing its surroundings, interpreting what the user wants, and adapting on the fly\.

With DuFlex, developers can start by customizing three aspects of a full\-duplex agent\.

## Context Organization

The information an agent can access largely determines the judgments it can make\. Developers can choose which audio and video feeds to connect and turn a user’s history, personal preferences, live device data, and in\-app events into context the model can understand\. Developers can decide, based on the needs of each scenario, what information to provide continuously and what to deliver only at specific moments\.

For example, an AI fitness coach could use a camera to check your form during strength training\. When you go for a run outdoors, the same coach could track your heart rate, pace, and route in real time\.

## Role and Rule Definition

Developers can use a system prompt to define an agent’s role, goals, areas of expertise, and rules of behavior, guiding it toward different strategies for solving problems\. For full\-duplex agents, they can also specify how to take part in live interactions, including when to step in, when to wait patiently, and how to respond when users interrupt or change their minds at any moment\.

For example, when you’re practicing English pronunciation, you might want your AI tutor to correct a mistake as soon as it hears one\. When you’re working on fluency, you might ask the same tutor to keep interruptions to a minimum and save its feedback for the end of the conversation\.

## Extending Tools and Actions

Developers can equip agents with tools suited to each situation, specifying what each tool does, what parameters it takes, and when to call it\. These tools let agents interact with the outside world and solve practical problems\. **A simple tool call can set a complex workflow in motion\.** Developers decide how each tool works\. They can call external services, run tasks in sequence or in parallel, and even delegate parts of the work to specialist agents\. They also control how to schedule tasks, how to respond if the user’s intent changes midway through, and how to relay results to both the model and the user\.

For example, a “Find Information” tool might run a quick web search to answer an everyday question\. For professional research, the same tool could coordinate several agents to search the literature in parallel, cross\-check their findings, and compile a research report\.

To make it easier to explore this design space, we’ll provide the **DuFlex Gallery development framework** and a companion **Skill**\. Even if you’ve never written code, you can open the project in a Coding Agent and describe in everyday language what you want your agent to do and how you want it to interact with you\.

# Looking Ahead

There’s still plenty to explore with DuFlex\. We look forward to tools that can provide agents with omnimodal feedback on the outcomes of their actions, and to agents that build on what they learn over time as they work with us\. We also envision a future where specialized skills that depend on real\-time interaction can be packaged, reused, and shared much like today’s Skills\.

**We believe DuFlex can unlock new possibilities for human–AI collaboration, empowering everyone to define the intelligent interactions they need\.**

