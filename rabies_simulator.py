import random
import csv
import os
from abc import ABC, abstractmethod

# ------- Parâmetros da Simulação -------
num_humans             = 19000
num_dogs               = 2000
infection_factor       = 0.10
generations            = 20
connections_avg        = 8       # conexões entre indivíduos da mesma espécie
cross_connections_avg  = 5       # conexões entre indivíduos de espécies diferentes
number_of_executions   = 100     
dog_vaccination_rate   = 0.7
human_vaccination_rate = 0.6      # Porcentagem de vacinação de humanos em situação de exposição

ARQUIVO_CSV = "resultados_simulacao.csv"

# Define the abstract base class for states
class State(ABC):
    @abstractmethod
    def handle(self, individual):
        pass

class ProbabilisticStateHandler(State):
    transitions = []
    possibilities = []

    def handle(self, individual):
        chance = random.random()
        cumulative = 0
        for state, probability in zip(self.transitions, self.possibilities):
            cumulative += probability
            if chance < cumulative:
                individual.next_state = state()
                break


# <-------- Estados específicos dos Cachorros -------->
class DogHealthy(State):
    def handle(self, individual):
        if not isinstance(individual.next_state, DogSick):
            individual.next_state = self

class DogSick(ProbabilisticStateHandler):
    def __init__(self):
        self.transitions   = [DogDead, DogSick]
        self.possibilities = [0.7, 0.3]

class DogVaccinated(State):
    def handle(self, individual):
        individual.next_state = self

class DogDead(State):
    def handle(self, individual):
        individual.next_state = self
        
# </-------- Estados específicos dos Cachorros -------->

# <-------- Estados específicos dos Humanos -------->
class HumanHealthy(State):
    def handle(self, individual):
        if not isinstance(individual.next_state, HumanExposed):
            individual.next_state = self

class HumanExposed(ProbabilisticStateHandler):
    def __init__(self, prob_vaccinated=human_vaccination_rate):
        self.transitions   = [HumanImmune, HumanSick]
        self.possibilities = [prob_vaccinated, 1.0 - prob_vaccinated]

class HumanSick(ProbabilisticStateHandler):
    def __init__(self):
        self.transitions   = [HumanDead, HumanSick]
        self.possibilities = [0.5, 0.5]

class HumanImmune(State):
    def handle(self, individual):
        individual.next_state = self

class HumanDead(State):
    def handle(self, individual):
        individual.next_state = self

# </-------- Estados específicos dos Humanos -------->

class Action(ABC):
    @abstractmethod
    def infectionModifier(self):
        pass

class NoAction(Action):
    def infectionModifier(self):
        return 1.0

class CautionAction(Action):
    def infectionModifier(self):
        return 0.5

class AggressiveAction(Action):
    def infectionModifier(self):
        return 2.0

class Agent(ABC):
    @abstractmethod
    def decideAction(self, individual):
        pass

class UtilityBasedAgent(Agent):
    def __init__(self):
        self.utility_by_state = {
            "HumanHealthy": 0.9,
            "HumanExposed": 0.4,
            "HumanSick":    0.1,
            "HumanImmune":  1.0,
            "HumanDead":    0.0,
        }

    def perceiveUtility(self, individual):
        sick_neighbors = sum(1 for rel in individual.relations if isinstance(rel.state, DogSick))
        return {"state": individual.state.__class__.__name__, "sick_neighbors": sick_neighbors}

    def expectedUtility(self, individual, action, perception):
        state_utility    = self.utility_by_state.get(perception["state"], 0.5)
        neighbor_penalty = perception["sick_neighbors"] * 0.1
        action_modifier  = action.infectionModifier()
        return state_utility - (neighbor_penalty * action_modifier)

    def decideAction(self, individual):
        perception   = self.perceiveUtility(individual)
        actions      = [NoAction(), CautionAction()]
        best_action  = None
        best_utility = float('-inf')
        for action in actions:
            u = self.expectedUtility(individual, action, perception)
            if u > best_utility:
                best_utility = u
                best_action  = action
        individual.current_action = best_action

class DogAgent(Agent):
    def decideAction(self, individual):
        if isinstance(individual.state, DogSick):
            individual.current_action = AggressiveAction()
        else:
            individual.current_action = NoAction()

class HumanAgent(UtilityBasedAgent):
    def decideAction(self, individual):
        if isinstance(individual.state, HumanExposed):
            individual.current_action = NoAction()
            return
        super().decideAction(individual)

class Individual:
    def __init__(self, id, state, agent, species="Human"):
        self.id             = id
        self.species        = species
        self.state          = state
        self.next_state     = state
        self.relations      = []
        self.current_action = NoAction()
        self.agent          = agent

    def add_relation(self, other):
        if other not in self.relations:
            self.relations.append(other)
            other.relations.append(self)

    def __repr__(self):
        return (f"\nPerson(\n  id={self.id},\n  state={self.state.__class__.__name__},\n"
                f"  next_state={self.next_state.__class__.__name__},\n  relations={[r.id for r in self.relations]}\n)")

class Simulation:
    def __init__(self, population_size, infection_factor, generations, connections_avg,
                 num_dogs=200, cross_connections_avg=2,
                 vaccination_campaign=False, dog_vaccination_rate=0.7):
        self.infection_factor      = infection_factor
        self.generations           = generations
        self.connections_avg       = connections_avg
        self.num_dogs              = num_dogs
        self.cross_connections_avg = cross_connections_avg
        self.vaccination_campaign  = vaccination_campaign
        self.dog_vaccination_rate  = dog_vaccination_rate
        self.population            = self.createPopulation(population_size)

    def createPopulation(self, num_individuals):
        num_humans = num_individuals
        num_dogs   = self.num_dogs

        humans = [Individual(i, HumanHealthy(), HumanAgent(), "Human") for i in range(num_humans)]
        dogs   = [Individual(num_humans + j,
                             DogVaccinated() if (self.vaccination_campaign and random.random() < self.dog_vaccination_rate) else DogHealthy(),
                             DogAgent(), "Dog") for j in range(num_dogs)]

        prob_hh = self.connections_avg / max(num_humans - 1, 1)
        for i in range(num_humans):
            for j in range(i + 1, num_humans):
                if random.random() < prob_hh:
                    humans[i].add_relation(humans[j])

        prob_dd = self.connections_avg / max(num_dogs - 1, 1)
        for i in range(num_dogs):
            for j in range(i + 1, num_dogs):
                if random.random() < prob_dd:
                    dogs[i].add_relation(dogs[j])

        prob_hd = self.cross_connections_avg / max(num_dogs, 1)
        for human in humans:
            for dog in dogs:
                if random.random() < prob_hd:
                    human.add_relation(dog)

        initial_dog            = random.choice(dogs)
        initial_dog.state      = DogSick()
        initial_dog.next_state = DogSick()

        return humans + dogs

    def spreadVirus(self):
        for individual in self.population:
            if individual.species == "Dog" and isinstance(individual.state, DogSick):
                modifier = individual.current_action.infectionModifier()
                for contact in individual.relations:
                    self.tryToInfect(contact, individual, modifier)

    def tryToInfect(self, contact, source, source_modifier):
        effective_factor = self.infection_factor * source_modifier * contact.current_action.infectionModifier()
        effective_factor = min(effective_factor, 1.0)  # Fator de infecção nunca ultrapassa 100%

        if contact.species == "Human" and isinstance(contact.state, HumanHealthy) and isinstance(contact.next_state, HumanHealthy):
            if random.random() < effective_factor:
                contact.next_state = HumanExposed()
        elif contact.species == "Dog" and isinstance(contact.state, DogHealthy) and isinstance(contact.next_state, DogHealthy):
            if random.random() < effective_factor:
                contact.next_state = DogSick()

    # ---- MODIFICADO: run() agora retorna o relatório em vez de só imprimir ----
    def run(self):
        for generation in range(self.generations):
            for individual in self.population:
                individual.agent.decideAction(individual)
            self.spreadVirus()
            for individual in self.population:
                individual.state.handle(individual)
            for individual in self.population:
                individual.state = individual.next_state

        report_humans = {"HumanHealthy": 0, "HumanExposed": 0, "HumanSick": 0, "HumanImmune": 0, "HumanDead": 0}
        report_dogs   = {"DogHealthy": 0, "DogVaccinated": 0, "DogSick": 0, "DogDead": 0}

        for individual in self.population:
            stateName = individual.state.__class__.__name__
            if individual.species == "Human":
                if stateName in report_humans:
                    report_humans[stateName] += 1
            else:
                if stateName in report_dogs:
                    report_dogs[stateName] += 1

        num_humans = sum(report_humans.values())
        num_dogs   = sum(report_dogs.values())
        self.print_report(report_humans, report_dogs, num_humans, num_dogs)

        # Retorna dicionário com tudo para exportação
        return {**report_humans, **{"Dog_" + k: v for k, v in report_dogs.items()}}

    def print_report(self, report_humans, report_dogs, num_humans, num_dogs):
        labels_h = {"HumanHealthy": "Saudável", "HumanExposed": "Exposto",
                    "HumanSick": "Doente", "HumanImmune": "Imune", "HumanDead": "Morto"}
        labels_d = {"DogHealthy": "Saudável", "DogVaccinated": "Vacinado",
                    "DogSick": "Infectado", "DogDead": "Morto"}
        print(f"\n  HUMANOS (total: {num_humans})")
        for key, qtd in report_humans.items():
            print(f"    {labels_h.get(key, key):<12} {qtd:>5}  ({100*qtd/max(num_humans,1):.1f}%)")
        print(f"\n  CACHORROS (total: {num_dogs})")
        for key, qtd in report_dogs.items():
            print(f"    {labels_d.get(key, key):<12} {qtd:>5}  ({100*qtd/max(num_dogs,1):.1f}%)")


# ---- NOVO: função que exporta lista de resultados para CSV ----
def exportar_csv(resultados, cenario, caminho_arquivo):
    """
    resultados     : lista de dicionários, um por execução
    cenario        : string descritiva (ex: "Cenario_1_Sem_Vacina")
    caminho_arquivo: caminho completo do arquivo .csv
    """
    if not resultados:
        return

    # Monta cabeçalho: Cenario + Execucao + todas as colunas de dados
    colunas_dados = list(resultados[0].keys())
    cabecalho     = ["Cenario", "Execucao"] + colunas_dados

    # Decide se abre em modo append (arquivo já existe) ou write (arquivo novo)
    arquivo_existe = os.path.isfile(caminho_arquivo)
    modo           = "a" if arquivo_existe else "w"

    with open(caminho_arquivo, modo, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cabecalho)
        if not arquivo_existe:
            writer.writeheader()                      # escreve cabeçalho só na primeira vez
        for idx, linha in enumerate(resultados, start=1):
            writer.writerow({"Cenario": cenario, "Execucao": idx, **linha})

    print(f"\n  >> Dados exportados para: {caminho_arquivo}")


# ------- Simulation Execution -------
ARQUIVO_CSV = "resultados_simulacao.csv"

# Remove arquivo anterior para começar limpo a cada execução do script
if os.path.isfile(ARQUIVO_CSV):
    os.remove(ARQUIVO_CSV)

# --- Cenário 1 ---
print("=== Cenário 1 — Sem campanha de vacinação de cachorros ===")
resultados_c1 = []
for i in range(number_of_executions):
    sim    = Simulation(num_humans, infection_factor, generations, connections_avg,
                        num_dogs, cross_connections_avg, vaccination_campaign=False)
    resultado = sim.run()
    resultados_c1.append(resultado)

exportar_csv(resultados_c1, "Cenario_1_Sem_Vacina", ARQUIVO_CSV)

# --- Cenário 2 ---
print(f"\n=== Cenário 2 — Com campanha de vacinação ({dog_vaccination_rate*100:.0f}% dos cachorros) ===")
resultados_c2 = []
for i in range(number_of_executions):
    sim    = Simulation(num_humans, infection_factor, generations, connections_avg,
                        num_dogs, cross_connections_avg,
                        vaccination_campaign=True, dog_vaccination_rate=dog_vaccination_rate)
    resultado = sim.run()
    resultados_c2.append(resultado)

exportar_csv(resultados_c2, "Cenario_2_Com_Vacina", ARQUIVO_CSV)