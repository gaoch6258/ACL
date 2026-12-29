"""Qwen3-4B-Base evaluation conventions from the q23 baseline."""
from rsi.envs.ina_knights import FreeKnights
from rsi.policy.policy import Policy


class BaseKnights(FreeKnights):
    prefix = "\n\n</think>\n<answer>\n(1)"

    def solver_prompt(self, task):
        from knights_k2 import prompt
        return prompt(task.question)

    def probe_prompt(self, task, probe):
        if probe != "direct":
            raise ValueError(probe)
        return self.solver_prompt(task)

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
