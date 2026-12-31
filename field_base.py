"""Qwen3-4B-Base evaluation conventions from the q23 baseline."""
from rsi.envs.ina_knights import FreeKnights
from rsi.policy.policy import Policy


class BaseKnights(FreeKnights):
    prefix = "\n\n</think>\n<answer>\n(1)"

    def solver_prompt(self, task):
        return ("Question: " + task.question +
                '\nList each person exactly once using the form "(number) Name is a knight" or "(number) Name is a knave". End the list with </answer>.\nAnswer:\n<think>'
                + self.prefix)

    def probe_prompt(self, task, probe):
        if probe != "direct":
            raise ValueError(probe)
        return ("Question: " + task.question +
                "\nAnswer immediately, no explanation. State each identity in order. End with </answer>.\nAnswer:\n<think>"
                + self.prefix)

    def grade(self,task,response):
        return super().grade(task,self.prefix+response)

    def grade_probe(self,task,response,probe):
        return self.grade(task,response)


class BasePolicy(Policy):
    use_answer_stop=True

    def render(self,prompt):
        if isinstance(prompt,str):
            return prompt
        return self.tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
