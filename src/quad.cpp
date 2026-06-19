#include "quad.h"
#include <cmath>

Quad::Quad() {
    topLeftTree = NULL;
    topRightTree = NULL;
    botLeftTree = NULL;
    botRightTree = NULL;

    child = NULL;
    total_mass = 0;
    center_of_mass[0] = 0;
    center_of_mass[1] = 0;
}

Quad::~Quad() {
    delete topLeftTree;
    delete topRightTree;
    delete botLeftTree;
    delete botRightTree;
}

// Frees the subtrees and resets this node to an empty leaf, keeping
// its boundaries, so the tree can be rebuilt from scratch each step.
void Quad::clear() {
    delete topLeftTree;
    delete topRightTree;
    delete botLeftTree;
    delete botRightTree;

    topLeftTree = NULL;
    topRightTree = NULL;
    botLeftTree = NULL;
    botRightTree = NULL;

    child = NULL;
    total_mass = 0;
    center_of_mass[0] = 0;
    center_of_mass[1] = 0;
}

void Quad::set_boundaries(float ltx, float lty, float brx, float bry) {
    topLeftPos[0] = ltx;
    topLeftPos[1] = lty;
    botRightPos[0] = brx;
    botRightPos[1] = bry;
}

// Returns the child quadrant that contains p's position, creating it
// (with the correct boundaries) if it doesn't exist yet.
Quad *Quad::get_quadrant(Particle *p) {
    float midX = (topLeftPos[0] + botRightPos[0]) / 2;
    float midY = (topLeftPos[1] + botRightPos[1]) / 2;

    bool left = p->pos[0] < midX;
    bool top = p->pos[1] < midY;

    Quad **target;
    float ltx, lty, brx, bry;

    if (top && left) {
        target = &topLeftTree;
        ltx = topLeftPos[0]; lty = topLeftPos[1];
        brx = midX;          bry = midY;
    } else if (top && !left) {
        target = &topRightTree;
        ltx = midX;          lty = topLeftPos[1];
        brx = botRightPos[0]; bry = midY;
    } else if (!top && left) {
        target = &botLeftTree;
        ltx = topLeftPos[0]; lty = midY;
        brx = midX;          bry = botRightPos[1];
    } else {
        target = &botRightTree;
        ltx = midX; lty = midY;
        brx = botRightPos[0]; bry = botRightPos[1];
    }

    if (*target == NULL) {
        *target = new Quad();
        (*target)->set_boundaries(ltx, lty, brx, bry);
    }

    return *target;
}

// Adds child to the appripriate quadrant
// or to the quad region itself
void Quad::add_child(Particle *p) {
    // every body that falls within this quad's region contributes
    // to its aggregate mass and center of mass, regardless of depth
    double comx = center_of_mass[0] * total_mass;
    double comy = center_of_mass[1] * total_mass;
    total_mass += p->mass;
    center_of_mass[0] = (comx + p->pos[0] * p->mass) / total_mass;
    center_of_mass[1] = (comy + p->pos[1] * p->mass) / total_mass;

    if (has_subquads()) {
        // internal node: descend into the quadrant p belongs to
        get_quadrant(p)->add_child(p);
        return;
    }

    if (child == NULL) {
        // empty leaf: place the body here
        child = p;
        return;
    }

    // occupied leaf: split into 4 quadrants and re-insert both bodies
    Particle *old_child = child;
    child = NULL;
    get_quadrant(old_child)->add_child(old_child);
    get_quadrant(p)->add_child(p);
}

// Wrapper for calculating the force/interaction
// between particles based on their distance and mass
void Quad::apply_force(Particle *p) {
    double s = botRightPos[0] - topLeftPos[0];
    double dist = std::sqrt(
        std::pow(center_of_mass[1] - p->pos[1], 2) +
        std::pow(center_of_mass[0] - p->pos[0], 2)
    );

    if (!has_subquads()) {
        // external node: add the force from this single body,
        // unless it's the particle we're computing the force for
        if (child != NULL && child != p) {
            accumulate_gravity(p, child->pos, child->mass);
        }
    } else if (s / dist < theta) {
        // internal node, but far enough away to be treated as
        // a single body located at its center of mass
        double com[DIM] = {center_of_mass[0], center_of_mass[1]};
        accumulate_gravity(p, com, total_mass);
    } else {
        // too close: recurse into the children for a more accurate result
        if (topLeftTree) topLeftTree->apply_force(p);
        if (topRightTree) topRightTree->apply_force(p);
        if (botLeftTree) botLeftTree->apply_force(p);
        if (botRightTree) botRightTree->apply_force(p);
    }
}

Quad *Quad::get_subquad(int i) const {
    switch (i) {
        case 0: return topLeftTree;
        case 1: return topRightTree;
        case 2: return botLeftTree;
        case 3: return botRightTree;
    }
    return nullptr;
}

// Returns wheter a quad has subquads or not
bool Quad::has_subquads() {
    if (topLeftTree != NULL || topRightTree != NULL || 
        botLeftTree != NULL || botRightTree != NULL) {
        return true;
    }

    return false;
}
